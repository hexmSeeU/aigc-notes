{
  "title": "DPO（一）：从偏好模型到最优 Policy",
  "description": "从 Bradley-Terry 偏好模型与 KL 正则目标出发，推导最优分布，解释为何可以用 Policy 隐式表示 Reward。",
  "summary": "从 Bradley-Terry 偏好模型与 KL 正则目标出发，推导最优分布，解释为何可以用 Policy 隐式表示 Reward。",
  "date": "2026-12-22T19:00:00+08:00",
  "slug": "dpo-1",
  "categories": [
    "基础"
  ],
  "tags": [
    "DPO",
    "强化学习",
    "RLHF",
    "偏好优化"
  ],
  "draft": false,
  "math": true,
  "collection": "dpo",
  "episode": 1
}

前面学习 DDPO 时，我们假设已经有一个奖励函数，能够对每个生成结果给出分数，再通过 Policy Gradient 更新生成模型。实际中，判断一个样本究竟值几分可能很困难，判断两个样本中哪个更好却相对容易。

DPO（Direct Preference Optimization）从成对的偏好数据出发。原论文针对语言模型，后续 Diffusion-DPO 将同一思想扩展到扩散模型。这一篇先理解原始 DPO 的数学起点。

## 1 没有绝对 Reward，怎么训练 Reward Model？

设条件为 \(c\)，对应该条件的两个输出分别是 \(y_w\)（Winner，或 Chosen）和 \(y_l\)（Loser，或 Rejected）。数据集为

$$\mathcal D=\{(c,y_w,y_l)\}.$$

如果标注给出绝对分数，例如两个样本分别为 8 分与 3 分，可以直接训练一个回归模型。但只给出偏好 \(y_w\succ y_l\) 时，我们不知道任何真实绝对分数。

Bradley-Terry 模型假设存在一个潜在奖励 \(r(c,y)\)，并把偏好概率写成

$$P(y_w\succ y_l\mid c)=\frac{\exp(r(c,y_w))}{\exp(r(c,y_w))+\exp(r(c,y_l))}.$$

将分子和分母同时除以 \(\exp(r(c,y_w))\)，得到

$$\boxed{P(y_w\succ y_l\mid c)=\sigma(r(c,y_w)-r(c,y_l))}.$$

其中 \(\sigma(a)=1/(1+\exp(-a))\) 是 Sigmoid。这里只是在建模人类会选择哪个结果的概率，而不是生成模型输出某个结果的概率。

传统 RLHF 可以将奖励替换为可训练网络 \(r_\phi\)，对 Chosen / Rejected 样本对做极大似然估计，即最小化二分类损失：

$$\mathcal L_{\rm RM}=-\mathbb E_{\mathcal D}\left[\log\sigma\left(r_\phi(c,y_w)-r_\phi(c,y_l)\right)\right].$$

三个假想预测的对比：

| 预测 Winner 分数 | 预测 Loser 分数 | 差值 | Loss（约） |
| ---: | ---: | ---: | ---: |
| 3 | 1 | 2 | 0.127 |
| 103 | 101 | 2 | 0.127 |
| -8 | -10 | 2 | 0.127 |

同一条件下，两个分数同时加任意常数，偏好概率不变。我们可以利用相对监督学习偏好，但奖励的绝对零点不由这种数据唯一决定。注意，这不是无监督学习：偏好标签本身就是监督信号。

## 2 为什么最大化 Reward 还需要 KL 正则？

如果已经有一个评分函数，最直接的目标与 DDPO 相同：

$$\max_\pi\ \mathbb E_{y\sim\pi(\cdot\mid c)}[r(c,y)].$$

对于固定条件和有限动作空间，假设 policy 的表达能力不受限制，那么该线性目标的最优解可以将所有概率集中在 reward 最大的动作上。多个动作并列最高时，最优策略也可以在这些动作间分配概率。

对生成模型而言，这意味着单独优化 reward 可能损害多样性或原有生成能力，甚至让模型利用评价器的缺陷。但这是理论风险，不是实际有限训练必然发生坍缩的结论。

原始 DPO 推导从下面的 KL 正则强化学习目标出发：

$$\boxed{J(\pi)=\mathbb E_{y\sim\pi(\cdot\mid c)}[r(c,y)]-\beta D_{\rm KL}(\pi(\cdot\mid c)\|\pi_{\rm ref}(\cdot\mid c))}.$$

\(\pi_{\rm ref}\) 是冻结的参考模型，通常来自初始 SFT policy；\(\beta>0\) 控制正则强度。KL 的方向是当前 policy 到参考 policy，而不是反过来。它惩罚分布偏离，不保证维持所有模式。

例如仅存在 A、B 两个结果，奖励分别为 3、1，参考模型各以 50% 的概率产生它们。若当前模型生成 A 的概率是 \(p\)，则

$$J(p)=3p+(1-p)-\beta\left[p\log\frac{p}{0.5}+(1-p)\log\frac{1-p}{0.5}\right].$$

取 \(\beta=1\)：

| 当前 A 概率 | 期望 Reward | KL | \(J(p)\) |
| ---: | ---: | ---: | ---: |
| 50% | 2.000 | 0.000 | 2.000 |
| 80% | 2.600 | 0.193 | 2.407 |
| 100% | 3.000 | 0.693 | 2.307 |

100% 生成 A 虽然 reward 最高，却不是带 KL 正则的最优选择。

这里还要区分 DDPO-IS 的 Old Policy 与 DPO 的 Reference Policy。Old Policy 是每次 rollout 使用的旧采样模型，会在新一轮 rollout 时刷新；PPO clipping 主要用于约束局部更新。Reference Policy 在原始 DPO 整个训练过程中冻结，是固定参考，而不是旧数据的 importance sampling 分母。

## 3 推导最优 Policy 的解析解

现在固定条件 \(c\)，将其从符号中省略。最大化目标可以展开为

$$\begin{aligned}
J(\pi)
&=\sum_y\pi(y)r(y)-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\rm ref}(y)}\\
&=-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\rm ref}(y)\exp(r(y)/\beta)}.
\end{aligned}$$

分母并不天然归一化。为了将目标改写为两个分布之间的 KL，定义

$$Z=\sum_y\pi_{\rm ref}(y)\exp(r(y)/\beta),\qquad
q(y)=\frac{\pi_{\rm ref}(y)\exp(r(y)/\beta)}{Z}.$$

当 \(0<Z<\infty\) 时，\(q\) 是合法概率分布。于是

$$\begin{aligned}
J(\pi)&=-\beta\sum_y\pi(y)\log\frac{\pi(y)}{Zq(y)}\\
&=-\beta D_{\rm KL}(\pi\|q)+\beta\log Z.
\end{aligned}$$

由于 reward 和 reference 已固定，\(q\) 与 \(Z\) 不随正在优化的 \(\pi\) 变化。KL 非负，取 \(\pi=q\) 时达到最优值。因此得到：

$$\boxed{\pi^*(y\mid c)=\frac{\pi_{\rm ref}(y\mid c)\exp(r(c,y)/\beta)}{Z(c)}}.$$

这是不限制策略参数化形式时的解析解；实际神经网络未必能精确表示最优分布。还要求相关支持集与归一化条件成立。

最优 policy 就是 reference 乘以奖励的指数权重再归一化。沿用两个结果的例子：

$$\pi^*(A)=\frac{0.5\exp(3/\beta)}{0.5\exp(3/\beta)+0.5\exp(1/\beta)}
=\sigma(2/\beta).$$

取 \(\beta=1\)，A 的最优概率约为 88.1%。当 \(\beta\) 趋近于 0 时，在这个有限例子中概率集中到最高奖励的 A；当 \(\beta\) 越来越大时，最优策略接近 reference。

## 4 从最优 Policy 反解 Reward

将上述解析解移项、取对数：

$$\boxed{r(c,y)=\beta\log\frac{\pi^*(y\mid c)}{\pi_{\rm ref}(y\mid c)}+\beta\log Z(c)}.$$

因此，最优 policy 相对于 reference 的 log probability ratio 可以表示 reward，差一个只依赖条件的常数。

在实际训练中，当前 \(\pi_\theta\) 尚不是未知真实奖励的最优 policy。为什么可以用它来替换解析解中的 \(\pi^*\)？

关键是**重新参数化**。对任意与 reference 具有相同正概率支持集的归一化 policy \(\pi_\theta\)，定义其隐式奖励

$$\hat r_\theta(c,y)=\beta\log\frac{\pi_\theta(y\mid c)}{\pi_{\rm ref}(y\mid c)}.$$

若将这个隐式奖励代回 KL 正则最优解，得到的未归一化最优权重为

$$\pi_{\rm ref}(y\mid c)\exp(\hat r_\theta(c,y)/\beta)=\pi_\theta(y\mid c).$$

右边本身已经归一化，因此归一化常数为 1，隐式奖励对应的最优 policy 就是 \(\pi_\theta\) 本身。

这不是说任意当前模型都已经满足人类偏好，而是说可以用 policy 参数来表达某个 reward 函数。下一篇将利用偏好数据训练这个隐式 reward，从而同时获得它所对应的 policy。实际数据与模型能力有限，不能保证找到真实人类偏好下的最优策略。

## 参考资料

- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), NeurIPS 2023，第 3–4 节以及对 KL 正则最优 policy 的推导。
- 前置笔记：[DDPO 系列]({{< relref "/collections/ddpo" >}})。

## 小结与自检

**问题 1：没有绝对奖励标注，Reward Model 为什么仍然可以训练？**

参考答案：Bradley-Terry 模型使用两者奖励差值建模偏好概率。真实的 Winner / Loser 标签足以构造分类 loss，但不唯一决定奖励的绝对零点。

**问题 2：PPO clipping 和固定 reference 的 KL 约束有什么不同？**

参考答案：前者主要限制一次旧 rollout 上的局部代理更新，旧模型会刷新；后者惩罚相对固定参考分布的偏离。

**问题 3：最优 policy 解析解中的归一化常数 \(Z\) 为什么需要出现？**

参考答案：参考模型乘以指数奖励后通常不再归一化，除以这些权重的总和才能成为概率分布。

**问题 4：为何能够用尚未训练好的 \(\pi_\theta\) 表示隐式 reward？**

参考答案：每个满足支持条件的 policy 都可以定义一个 log ratio reward，使自己成为该隐式 reward 的 KL 正则最优 policy。DPO 拟合的是这个隐式 reward 对偏好数据的解释能力，不是直接假设当前模型已经最优。

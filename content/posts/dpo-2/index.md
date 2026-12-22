{
  "title": "DPO（二）：偏好损失、梯度与实际训练流程",
  "description": "将解析解代回 Bradley-Terry 模型，推导 DPO loss，用具体概率和 Teacher Forcing 走完训练过程。",
  "summary": "将解析解代回 Bradley-Terry 模型，推导 DPO loss，用具体概率和 Teacher Forcing 走完训练过程。",
  "date": "2026-12-22T19:00:00+08:00",
  "slug": "dpo-2",
  "categories": [
    "基础"
  ],
  "tags": [
    "DPO",
    "强化学习",
    "RLHF",
    "偏好优化",
    "PyTorch"
  ],
  "draft": false,
  "math": true,
  "collection": "dpo",
  "episode": 2
}

上一篇已经得到带 KL 正则目标的最优 policy 解析解，以及反向定义的隐式 reward。这一篇将二者接回 Bradley-Terry 模型，最终得到可以直接训练生成模型的损失。

## 1 为什么归一化常数可以消失？

最优 policy 对应的 reward 表达式为

$$r(c,y)=\beta\log\frac{\pi^*(y\mid c)}{\pi_{\rm ref}(y\mid c)}+\beta\log Z(c).$$

偏好数据中的 Winner 和 Loser 对应同一个条件 \(c\)，Bradley-Terry 模型只用到二者的奖励差。因此：

$$\begin{aligned}
r_w-r_l
&=\beta\log\frac{\pi^*(y_w\mid c)}{\pi_{\rm ref}(y_w\mid c)}
 +\beta\log Z(c)\\
&\quad-\beta\log\frac{\pi^*(y_l\mid c)}{\pi_{\rm ref}(y_l\mid c)}
 -\beta\log Z(c)\\
&=\beta\log\frac{\pi^*(y_w\mid c)}{\pi_{\rm ref}(y_w\mid c)}
-\beta\log\frac{\pi^*(y_l\mid c)}{\pi_{\rm ref}(y_l\mid c)}.
\end{aligned}$$

两个归一化项彼此抵消。我们不必显式计算整个输出空间上的配分函数 \(Z(c)\)。

下一步用可训练 policy \(\pi_\theta\) 参数化隐式 reward，把它代入偏好分类的负对数似然，得到：

$$\boxed{\mathcal L_{\rm DPO}=-\mathbb E_{\mathcal D}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid c)}{\pi_{\rm ref}(y_w\mid c)}-\beta\log\frac{\pi_\theta(y_l\mid c)}{\pi_{\rm ref}(y_l\mid c)}\right)\right]}.$$

这就是原始 DPO 损失。不需要单独训练奖励网络，也不需要运行显式的在线 RL 优化器。

## 2 Loss 的直观含义

令 \(s_w=\log(\pi_\theta(y_w\mid c)/\pi_{\rm ref}(y_w\mid c))\)，\(s_l\) 类似地表示 Loser 的 log ratio。对一对样本：

$$\mathcal L=-\log\sigma(\beta(s_w-s_l)).$$

DPO 希望 Winner 相比 reference 的相对概率提升幅度大于 Loser 的相对提升幅度。等价地，令 \(z=\beta(s_w-s_l)\)，则

$$z=\beta\log\frac{\pi_\theta(y_w\mid c)/\pi_\theta(y_l\mid c)}{\pi_{\rm ref}(y_w\mid c)/\pi_{\rm ref}(y_l\mid c)}.$$

它比较当前 policy 与 reference 的好坏样本概率比（odds），而不是比较两个样本的绝对概率。

数值例子中假设只有两个可能结果，reference 产生 Winner 和 Loser 的概率分别为 0.2、0.8，取 \(\beta=1\)。

| 当前 Winner 概率 | 当前 Loser 概率 | Winner ratio | Loser ratio | DPO loss（约） |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.8 | 1.0 | 1.0 | 0.693 |
| 0.4 | 0.6 | 2.0 | 0.75 | 0.318 |
| 0.8 | 0.2 | 4.0 | 0.25 | 0.061 |

第二行中 Winner 的概率仍低于 Loser，却已经得到更小的损失，因为它相对于原始分布的提升更大。

在具有大量可能输出的模型中，DPO 只直接优化这对样本的相对变化差；Winner 与 Loser 可以同时降低绝对概率，只要 Loser 下降得更多，偏好损失仍可能下降。

## 3 梯度推动什么变化？

对一对固定的偏好数据，使用 \(z=\beta(s_w-s_l)\)。因为

$$\frac{d[-\log\sigma(z)]}{dz}=-\sigma(-z),$$

而 reference 保持冻结，所以

$$\nabla_\theta\mathcal L=-\beta\sigma(-z)\left[\nabla_\theta\log\pi_\theta(y_w\mid c)-\nabla_\theta\log\pi_\theta(y_l\mid c)\right].$$

梯度下降倾向于强化 Winner 的 log probability、抑制 Loser 的 log probability，两项共享一个动态权重 \(\beta\sigma(-z)\)。

当这对偏好已经较好地满足时，\(z\) 较大，权重减小；当模型偏向 Loser 时，权重增大。不过神经网络参数是共享的，多样本合并后的更新不保证单个 Winner 的绝对概率必然增加。

## 4 一轮完整的 DPO 训练

### 准备数据与模型

数据集中的每条记录为 \((c,y_w,y_l)\)，这样的偏好对可以预先由人工或其他评价器标注。例如同一个关于扩散模型的问题，有一个正确解释与一个错误解释。数据在原始 DPO 的离线训练过程中保持固定。

通常从一份初始 policy 复制出两个模型：

- Policy Model \(\pi_\theta\)：计算 log probability，保留梯度，参与参数更新。
- Reference Model \(\pi_{\rm ref}\)：冻结参数，提供固定的参考 log probability。

Reference 不等于 DDPO 中每轮刷新的 Old Policy。

### 计算四个序列 log probability

语言模型是自回归模型。对于固定的回答 \(y=(w_1,\ldots,w_N)\)，有

$$\pi_\theta(y\mid c)=\prod_{k=1}^{N}\pi_\theta(w_k\mid c,w_{<k}),\qquad
\log\pi_\theta(y\mid c)=\sum_{k=1}^{N}\log\pi_\theta(w_k\mid c,w_{<k}).$$

这里的 \(w_k\) 是偏好数据集里已有的 token，而不是当前模型重新生成的 token。使用 Teacher Forcing 可以在一次前向中根据已知前缀得到各位置的 logits，再取目标 token 的 log probability。

完整回答的似然按需要包含 EOS 等终止 token。计算时只对回答 token 求和，不将 prompt 或 padding 的 log probability 纳入回答似然；应在截断、模板和分词方式上保持两个模型及两个回答的一致性。

| 数据 | 当前 Policy | Reference |
| --- | --- | --- |
| Winner | \(\log\pi_\theta(y_w\mid c)\) | \(\log\pi_{\rm ref}(y_w\mid c)\) |
| Loser | \(\log\pi_\theta(y_l\mid c)\) | \(\log\pi_{\rm ref}(y_l\mid c)\) |

Reference 固定，数据也固定，因此 reference log probability 可以提前计算并缓存，避免每次训练都调用参考模型。

### 计算 Loss 并更新

假设初始 policy 与 reference 的行为完全相同，那么第一个参数更新之前，它们对所有固定回答的 log probability 都相同，所以 \(s_w=s_l=0\)。最初的标准 DPO loss 为

$$-\log\sigma(0)=\log 2\approx0.693.$$

这并不表示梯度为零。虽然 log ratio 的值是零，policy log probability 仍然对当前参数可微，而 reference 的 log probability 不参与梯度计算。

一个简化的 PyTorch 训练步骤如下。这里的 sequence_log_prob 是需要实现的示意接口，返回按每个回答求和的序列 log probability；实际代码要额外处理 batch、padding、mask、EOS 与混合精度。

~~~python
import torch
import torch.nn.functional as F

for batch in preference_loader:
    # 已有的 chosen/rejected 回答，直接 teacher forcing
    logp_w = sequence_log_prob(policy, batch.prompt, batch.chosen)
    logp_l = sequence_log_prob(policy, batch.prompt, batch.rejected)

    # Reference 保持冻结；也可以从预计算缓存读出
    with torch.no_grad():
        ref_w = sequence_log_prob(reference, batch.prompt, batch.chosen)
        ref_l = sequence_log_prob(reference, batch.prompt, batch.rejected)

    winner_ratio = logp_w - ref_w
    loser_ratio = logp_l - ref_l
    logits = beta * (winner_ratio - loser_ratio)
    loss = -F.logsigmoid(logits).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
~~~

继续取下一批固定偏好数据，像普通监督学习一样遍历多个 epoch。不需要重新生成回答，不需要 reward model 的实时评分，也不需要 PPO clipping 或 Importance Sampling。这里的 log ratio 用来定义隐式奖励，不是为了用旧 rollout 估计新 policy 的 Policy Gradient。

## 5 DPO 与 DDPO 的比较

| 对比项 | DDPO | DPO |
| --- | --- | --- |
| 主要监督信号 | Reward / Advantage | 成对偏好标签 |
| 数据来源 | 在线采集的去噪轨迹 | 固定偏好数据集 |
| 核心优化方式 | Policy Gradient | 偏好分类 |
| 概率比值的分母 | Old Policy，随 rollout 刷新 | Reference Policy，冻结 |
| 是否复用数据 | IS 版本可复用最近的 rollout | 可遍历固定偏好数据集 |
| PPO Clipping | DDPO-IS 的常用设计 | 不需要 |
| 首次 loss | Advantage 均值为零时 IS loss 为零 | 同初始化时为 \(\log2\) |

DPO 把强化学习的显式 reward 建模与 policy 优化合并为一个训练目标，但它并不解决所有问题：

- 训练质量依赖 Winner / Loser 偏好标签的准确性与数据覆盖。
- 理论推导中的 KL 正则不等于有限数据训练自动满足严格 KL 约束。例如只有一对无噪声偏好时，提高 log odds margin 可以不断降低经验损失，甚至趋向分布集中。
- 避免在线 rollout 成本不代表没有数据制作代价。生成候选、标注偏好，以及两份模型的前向都需要资源。
- 原始 DPO 假定完整输出的 log probability 可计算；语言模型的自回归分解满足这个条件，但扩散模型通常很难直接计算最终图片的边缘 log likelihood。

最后一点就是后续 Diffusion-DPO 要解决的问题：如何用扩散模型的去噪训练目标构建对最终样本 log probability ratio 的可计算代理？

## 参考资料

- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), NeurIPS 2023，第 4 节的 DPO objective 与梯度分析。
- 后续阅读：Wallace et al., [Diffusion Model Alignment Using Direct Preference Optimization](https://arxiv.org/abs/2311.12908), CVPR 2024。

## 小结与自检

**问题 1：DPO 为什么不用计算归一化常数？**

参考答案：Bradley-Terry 模型使用两个同条件样本的 reward 差值；只依赖条件的 \(\beta\log Z(c)\) 会相互抵消。

**问题 2：DPO 是否一定使 Winner 的绝对生成概率上升？**

参考答案：不一定。它直接优化相对于 reference 的 Winner 和 Loser 的 log probability ratio 差值，而不是绝对概率。

**问题 3：训练开始时 DPO loss 为什么等于约 0.693？**

参考答案：若 policy 与 reference 完全相同，两个 log ratio 均为零，\(-\log\sigma(0)=\log2\)。但当前 policy 的 log probability 仍然可微，reference 固定，因此梯度通常不为零。

**问题 4：DPO 为什么不需要 Importance Sampling？**

参考答案：DPO 原始方法是在固定偏好数据上的分类似然优化，不试图用旧 policy 的样本无偏估计当前 policy 的期望奖励梯度。

**问题 5：DPO 与 Diffusion-DPO 之间的关键障碍是什么？**

参考答案：语言模型可以用 teacher forcing 计算完整回答的 log probability；扩散模型的最终样本似然需要边缘化中间生成路径，通常不能直接求值。Diffusion-DPO 需要从可计算的扩散训练量出发构造代理目标。

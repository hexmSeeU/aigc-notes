{
  "title": "DDPO（二）：Importance Sampling 与 PPO Clipping",
  "description": "从 on-policy 梯度出发，解释如何复用 rollout、为什么概率比值会带来高方差，以及 PPO clipping 的具体作用。",
  "summary": "从 on-policy 梯度出发，解释如何复用 rollout、为什么概率比值会带来高方差，以及 PPO clipping 的具体作用。",
  "date": "2026-12-22T16:00:00+08:00",
  "slug": "ddpo-2",
  "categories": [
    "基础"
  ],
  "tags": [
    "DDPO",
    "强化学习",
    "Importance Sampling",
    "PPO"
  ],
  "draft": false,
  "math": true,
  "collection": "ddpo",
  "episode": 2
}

DDPO-SF 已经给出了从最终奖励到每一步去噪梯度的方法。问题在于，生成一批视频的成本通常很高。如果每次更新参数都要生成一批新视频，那么训练数据的复用率非常低。

这一篇讨论如何将一次 rollout 复用多次，以及这种复用为什么需要受到限制。

## 1 数据为什么会过期

假设用 \(\theta_{\rm old}\) 采样一批轨迹，再执行一次 optimizer step 得到 \(\theta\)。现在固定的训练记录来自旧模型，而下一次需要的 on-policy 期望是对新模型采样。

严格的 DDPO-SF 梯度估计要求数据来自当前参数。因此，在不作校正的情况下，梯度可以拆成多个 micro-batch 累积，但需要在累积结束后才执行一次参数更新。参数一旦改变，下一次严格的 on-policy 更新需要重新 rollout。

Importance Sampling（重要性采样，IS）提供了一种校正不同采样分布的数学工具。

## 2 Importance Sampling 的原理

希望计算新分布 \(p\) 下的期望，但手上只有旧分布 \(q\) 采样的数据。在 \(q\) 覆盖目标积分所需支持集的条件下，有

$$\begin{aligned}
\mathbb E_{x\sim p}[f(x)]&=\int p(x)f(x)\,dx\\
&=\int q(x)\frac{p(x)}{q(x)}f(x)\,dx\\
&=\mathbb E_{x\sim q}\left[\frac{p(x)}{q(x)}f(x)\right].
\end{aligned}$$

直接对完整去噪轨迹进行这种校正时，比值是整个轨迹的密度比：

$$\frac{p_\theta(\tau\mid c)}{p_{\theta_{\rm old}}(\tau\mid c)}=\prod_{t=1}^{T}\frac{p_\theta(x_{t-1}\mid x_t,t,c)}{p_{\theta_{\rm old}}(x_{t-1}\mid x_t,t,c)}.$$

多步比值相乘可能带来非常大的方差。DDPO-IS 采用的是逐步比值的局部代理，而不是这个完整轨迹比值。定义

$$\rho_{i,t}(\theta)=\frac{p_\theta(x_{t-1}^{(i)}\mid x_t^{(i)},t,c)}{p_{\theta_{\rm old}}(x_{t-1}^{(i)}\mid x_t^{(i)},t,c)}.$$

它对应的局部代理梯度（使用固定 Advantage 表述）为：

$$g_{\rm IS}=\mathbb E_{\tau\sim p_{\theta_{\rm old}}}\left[\sum_t A\,\rho_t(\theta)\nabla_\theta\log p_\theta(x_{t-1}\mid x_t,t,c)\right].$$

局部比值只校正旧 state 上当前 action 的密度差异，没有完整校正新旧模型的 state 分布以及后续回报分布。因此它并非任意参数差距下的无偏完整轨迹估计；在旧参数附近才是合理的局部优化近似。

## 3 为什么 IS 的 Loss 里没有 log probability？

为方便阅读，将一步去噪密度记为 \(p_\theta\)。固定旧模型与 action 时：

$$\begin{aligned}
\nabla_\theta\rho_t
&=\nabla_\theta\frac{p_\theta}{p_{\theta_{\rm old}}}\\
&=\frac{1}{p_{\theta_{\rm old}}}\nabla_\theta p_\theta\\
&=\rho_t\nabla_\theta\log p_\theta.
\end{aligned}$$

所以未裁剪的代理损失可以直接写成

$$\mathcal L_{\rm IS}=-\frac1{GT}\sum_{i,t}A_i\rho_{i,t}.$$

其梯度正好产生前面的局部校正项。不需要在这个 ratio 后面再乘一个 log probability。

假设 Advantage 和 old log probability 已停止梯度，两种代码写法的梯度等价（数值一般不同）：

~~~python
ratio = (log_prob - old_log_prob).exp()
loss1 = -(advantage * ratio).mean()
loss2 = -(advantage * ratio.detach() * log_prob).mean()
~~~

第二种写法必须对 ratio 停止梯度。如果去掉 detach，乘积求导会额外产生一个并不需要的梯度项。后面加入 PPO clipping 时，直接使用第一种 ratio 代理更清楚。

## 4 理论无偏的 IS，为什么有限样本下不稳定？

完整的 IS 在满足支持集等条件时理论上无偏，但这不等于有限数量的样本一定能给出精确估计。

考虑只有两种离散 action 的例子：

| Action | 旧模型 \(q\) | 新模型 \(p\) |
| --- | ---: | ---: |
| A | 0.01 | 0.50 |
| B | 0.99 | 0.50 |

如果要估计新模型下出现 A 的概率，令 \(f(A)=1\)、\(f(B)=0\)，目标期望为 0.5。旧模型采到 A 时的重要性权重为 \(0.5/0.01=50\)。

只从旧模型独立采样 16 次，普通蒙特卡洛重要性估计为

$$\widehat J=\frac1{16}\sum_{i=1}^{16}\frac{p(x_i)}{q(x_i)}f(x_i).$$

如果没有采到 A，估计值是 0，这种情况的概率为 \(0.99^{16}\approx85.1\%\)。

如果恰好采到一次 A，另外 15 个都是 B，那么

$$\widehat J=\frac{50+15\times0}{16}=3.125.$$

3.125 不是概率，而是普通 IS 的有限样本估计值。它不保证落在 \([0,1]\) 中。设采到 A 的次数为 \(K\)，则 \(K\) 服从二项分布、\(\mathbb E[K]=16\times0.01\)，所以跨无数批次的期望仍为

$$\mathbb E[\widehat J]=(50/16)\mathbb E[K]=0.5.$$

单批次却可能严重偏离真值。对于 Policy Gradient，类似的极高权重可能放大少数样本的梯度，而旧模型没有覆盖到的好轨迹无法凭权重凭空出现。这个例子说明方差风险，不意味着任意单个大的 ratio 都能证明整个模型分布变化很大。

DDPO 还有前面提到的局部代理误差。IS 高方差与局部代理误差是两个不同的问题。

## 5 PPO Clipping 限制继续强化的幅度

假设某个 action 的 Advantage 为 \(A=2\)，未裁剪 loss 为 \(-2\rho\)。从损失数值看，ratio 可以不断变大，但这会使旧数据越来越不适合估计新的 policy。

PPO 使用如下裁剪代理损失：

$$\boxed{\mathcal L_{\rm PPO}=-\frac1{GT}\sum_{i,t}\min\left(\rho_{i,t}A_i,\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)}.$$

用教学超参数 \(\epsilon=0.2\) 说明（不代表 DDPO 论文的训练超参数）。

| Advantage | 已经充分强化时的情况 | 代理梯度 |
| --- | --- | --- |
| \(A>0\) | \(\rho>1.2\)，好 action 概率已提高很多 | 该样本不再提供进一步提高概率的梯度 |
| \(A<0\) | \(\rho<0.8\)，坏 action 概率已降低很多 | 该样本不再提供进一步降低概率的梯度 |

例如 \(A=2,\rho=1.5\)：普通损失为 \(-3\)，裁剪后为 \(-2.4\)。若 \(A=-2,\rho=0.5\)，普通损失为 \(1\)，裁剪后为 \(1.6\)。

为什么不是直接对所有 ratio 进行 clip？如果模型反而降低了好 action 的概率，或者提高了坏 action 的概率，就应该继续保留纠正方向的梯度。外面的 min 保留较保守的代理目标，正负 Advantage 对应的有效裁剪侧不同。

注意：clipping 不是硬性的参数约束，也不保证所有 ratio 都在区间中；模型参数在样本之间共享，其他样本的梯度仍可改变某个已被裁剪的 action。它是以引入偏差换取更稳定的局部更新的设计，不能彻底解决探索覆盖不足。

## 6 每轮 Rollout 的第一次 Loss 为什么可能为零？

在一次新 rollout 开始之前，令 \(\theta_{\rm old}\leftarrow\theta_{\rm current}\)。在这批数据的第一次参数更新之前（模型行为一致时）所有 ratio 是 1，所以如果整批 Advantage 的均值为零，并且每条轨迹有相同的步数，则

$$\mathcal L_{\rm PPO}=-\frac1{GT}\sum_{i,t} A_i=-\frac1G\sum_i A_i=0.$$

这不代表模型学不动，因为 ratio 的数值是 1，不代表它的梯度是 0：

$$\left.\nabla_\theta\rho_t\right|_{\theta=\theta_{\rm old}}=\left.\nabla_\theta\log p_\theta\right|_{\theta=\theta_{\rm old}}.$$

分母是固定旧密度，分子仍然是当前模型的可微计算。因此第一次更新的梯度正好退化为使用相同 Advantage 的 DDPO-SF 梯度。

每一轮重新 rollout 后都发生一次这样的重置。若采用 mini-batch，Advantage 在当前 mini-batch 上的均值不一定为零；其他损失项、随机层或数值误差也可能使实际日志里的 loss 不恰好为零。

## 参考资料

- Black et al., [Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301), ICLR 2024，第 4 节的 DDPO-IS。
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017。

## 小结与自检

**问题 1：为什么不在 ratio 后直接乘 log probability？**

参考答案：ratio 本身的梯度已经是 ratio 乘 log probability 的梯度；再乘 log probability 会多出一项，除非将 ratio 停止梯度作为权重。

**问题 2：旧模型概率 1%，新模型 50%，16 个样本中只采到一次该 action 时，3.125 怎么得出？**

参考答案：该样本的权重为 50，其余样本对此事件的贡献为 0，所以平均值为 50/16。它是估计值，不是真实概率。

**问题 3：Clipping 是否保证新旧模型足够接近？**

参考答案：不保证。它只让某些已经被充分强化的样本失去进一步强化的代理梯度，并非全局硬约束。

**问题 4：每轮 rollout 的第一次 PPO loss 为零为什么还能反传？**

参考答案：整批 Advantage 均值为零时，ratio=1 导致损失值为 0，但 ratio 可微。第一次更新的梯度与相同条件下的 SF 梯度一致；IS 的复用价值主要体现在后续更新。

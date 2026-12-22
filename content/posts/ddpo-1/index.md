{
  "title": "DDPO（一）：从扩散模型到 Policy Gradient",
  "description": "把去噪轨迹写成 MDP，解释最终样本的奖励如何转化为每一步去噪的概率梯度。",
  "summary": "把去噪轨迹写成 MDP，解释最终样本的奖励如何转化为每一步去噪的概率梯度。",
  "date": "2026-12-22T16:00:00+08:00",
  "slug": "ddpo-1",
  "categories": [
    "基础"
  ],
  "tags": [
    "DDPO",
    "扩散模型",
    "强化学习",
    "Policy Gradient"
  ],
  "draft": false,
  "math": true,
  "collection": "ddpo",
  "episode": 1
}

假设已经有一个预训练好的视频生成模型。它能够生成合理的视频，但是动作有时不符合控制信号，运动中的人物也可能模糊。如果有一个评价器能够给生成视频打分，我们能否直接优化分数，而不再寻找新的真实视频作为监督？

DDPO（Denoising Diffusion Policy Optimization）提供了一种答案。论文原本在文生图场景中验证，下面沿用同样的数学形式讨论图片或视频 latent。重点不是训练一个玩游戏的 agent，而是用强化学习更新生成模型本身。

## 1 从最终生成结果出发

令条件为 \(c\)，完整去噪轨迹为 \(\tau=(x_T,x_{T-1},\ldots,x_0)\)。最终生成结果是 \(x_0\)，奖励评价器提供 \(R(x_0,c)\)。我们想最大化：

$$J(\theta)=\mathbb E_{x_0\sim p_\theta(\cdot\mid c)}[R(x_0,c)].$$

为什么不是只对最后一步 \(p_\theta(x_0\mid x_1,1,c)\) 求期望？因为 \(x_1\) 本身也是模型随机生成的，前面每一步都影响最终结果。完整轨迹的联合密度可以写成：

$$p_\theta(\tau\mid c)=p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t,t,c).$$

最终样本的分布是它的边缘分布：

$$p_\theta(x_0\mid c)=\int p_\theta(\tau\mid c)\,dx_1\cdots dx_T.$$

因此也可以对完整轨迹采样，但仍然只评价最终样本：

$$J(\theta)=\mathbb E_{\tau\sim p_\theta(\cdot\mid c)}[R(x_0,c)].$$

两个优化目标完全等价。变化的只是采样对象：第一种只观察终点，第二种同时记录生成过程。多步去噪的最终边缘密度通常难以直接求值，但每一步随机高斯转移的密度可以计算。

## 2 把去噪写成强化学习中的 MDP

| 概念 | DDPO 中的含义 |
| --- | --- |
| State | \(s_t=(x_t,t,c)\)，当前 latent、时间步与条件 |
| Action | \(a_t=x_{t-1}\)，实际采样得到的下一步 latent |
| Policy | \(p_\theta(x_{t-1}\mid x_t,t,c)\) |
| Trajectory | 从 \(x_T\) 到 \(x_0\) 的完整去噪轨迹 |
| Reward | 中间步骤奖励为零；终点获得 \(R(x_0,c)\) |

这里的 action 不是网络预测的噪声，而是根据网络输出和采样规则得到的下一步随机 latent。给定同一个 state，随机采样器可以产生不同的 action。

## 3 模型预测的是噪声，怎么得到 action 的概率？

以标准 DDPM 为例，令 \(\alpha_t=1-\beta_t\)、\(\bar\alpha_t=\prod_{k=1}^{t}\alpha_k\)。噪声预测网络给出 \(\epsilon_\theta(x_t,t,c)\)，由此可以算出反向均值：

$$\mu_\theta(x_t,t,c)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t,c)\right).$$

假设采样方差 \(\sigma_t^2>0\) 由 scheduler 固定，那么采样为：

$$x_{t-1}=\mu_\theta(x_t,t,c)+\sigma_t z_t,\qquad z_t\sim\mathcal N(0,I).$$

所以 policy 是高斯分布：

$$p_\theta(x_{t-1}\mid x_t,t,c)=\mathcal N(x_{t-1};\mu_\theta(x_t,t,c),\sigma_t^2 I).$$

如果 latent 有 \(d\) 个标量，完整 action 的对数概率密度为

$$\log p_\theta(x_{t-1}\mid x_t,t,c)=-\frac d2\log(2\pi\sigma_t^2)-\frac{\lVert x_{t-1}-\mu_\theta(x_t,t,c)\rVert^2}{2\sigma_t^2}.$$

对连续变量，严格来说这里是概率**密度**的对数，不是采到某个精确实数的概率。

这解释了为什么网络不需要直接输出似然：只要它决定了高斯转移的均值，就能够计算已知 action 的密度。DDPM 例子是为了说明原理；DDPO 也可使用带随机性的 DDIM。以上密度公式要求参与该估计的随机转移具有非零方差；确定性的 ODE 或零方差末步不能直接套用这个普通高斯密度公式。

## 4 Policy Gradient：奖励如何进入模型梯度？

为了突出数学关系，暂时固定条件 \(c\)，将目标展开：

$$J(\theta)=\int p_\theta(\tau\mid c)R(x_0,c)\,d\tau.$$

假设奖励只依赖采样结果、不直接依赖参数，在通常的可交换求导与积分的条件下：

$$\nabla_\theta J(\theta)=\int R(x_0,c)\nabla_\theta p_\theta(\tau\mid c)\,d\tau.$$

用到 Log-Derivative Trick（对于正密度）：

$$\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta.$$

代回积分并重新写成期望：

$$\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[R(x_0,c)\nabla_\theta\log p_\theta(\tau\mid c)\right].$$

轨迹概率是各步概率的乘积；初始噪声分布通常固定，与 \(\theta\) 无关。取对数再求梯度：

$$\boxed{\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[R(x_0,c)\sum_{t=1}^{T}\nabla_\theta\log p_\theta(x_{t-1}\mid x_t,t,c)\right]}.$$

一个终点奖励由此给整条轨迹上的 action 提供信用信号。每一步共享这个终点奖励，而不是一定要找到每一步的单独监督。

计算似然梯度时，把已采样的 \(x_t,x_{t-1}\) 当作固定数据；梯度只通过当前网络、均值和 log probability 传播。不需要对奖励评价器求导，也不需要将整个生成过程保留在反向传播的计算图中。

## 5 从 Policy Gradient 反过来构造 Loss

平时的监督学习往往先给出 loss，再计算梯度。这里反过来，先推导需要的梯度，再构造一个能产生对应梯度的代理损失。

对一批由当前模型采样的固定轨迹，可以构造 DDPO-SF（Score Function，即 REINFORCE）的样本损失：

$$\mathcal L_{\rm SF}=-\frac{1}{GT}\sum_{i=1}^{G} R_i\sum_{t=1}^{T}\log p_\theta(x_{t-1}^{(i)}\mid x_t^{(i)},t,c).$$

其中 \(G\) 是轨迹数，\(T\) 是去噪步数。除以 \(T\) 是等长轨迹下的梯度缩放，不改变优化方向。奖励、latent 和采样分布均作为固定记录。这个损失的梯度与期望奖励的梯度估计方向相反，因此梯度下降相当于沿着期望奖励的梯度估计方向更新。代理损失的数值不等于负的期望奖励：它们的联系在梯度上，并且依赖 on-policy 的采样点。

实际学习中常将奖励替换成 Advantage：

$$A_i=R_i-b.$$

例如四个奖励为 \(8,6,4,2\)，减去均值 5 得到 \(+3,+1,-1,-3\)。正 Advantage 提高采样 action 的概率密度，负 Advantage 降低它。在精确的 Policy Gradient 论证中，baseline 应与当前 action 的随机选择无关；同组内包含自身的样本均值是教学上方便的中心化方式，有限样本下可能改变梯度尺度。原论文的基本推导使用 reward，下面的例子采用固定 Advantage 便于理解。

代入固定方差的高斯 log probability，在 DDPO-SF 中还可写出相同梯度的加权平方误差：

$$\mathcal L_{\rm SF}=\frac1{GT}\sum_{i,t}\frac{A_i}{2\sigma_t^2}\lVert x_{t-1}^{(i)}-\mu_\theta(x_t^{(i)},t,c)\rVert^2+\text{const}.$$

正权重使均值向 rollout 的 action 靠近，负权重使均值远离。可见，这个监督目标是自己采样得到的中间 latent，而不是来自真实训练数据的干净样本，也不是原本的 Flow Matching 监督。

## 参考资料

- Black et al., [Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301), ICLR 2024，尤其是第 4 节的 MDP 与两种梯度估计。
- 前置笔记：[理解 DDPM]({{< relref "/collections/ddpm" >}})。

## 小结与自检

**问题 1：为什么可以把对最终结果的期望改写成对完整轨迹的期望？**

参考答案：最终样本是联合轨迹分布的边缘变量；奖励只依赖终点。积分掉中间变量后，两个目标严格相同。

**问题 2：网络输出噪声，怎么算 action 的密度？**

参考答案：噪声预测可转换为反向均值；给定 scheduler 的非零方差后，高斯转移完全确定，可以对保存的 action 求 log probability。

**问题 3：为什么奖励不可微也可以训练？**

参考答案：Policy Gradient 将导数放在 policy 的 log probability 上。奖励只是一个固定权重，采样轨迹也视为固定数据。

**问题 4：为什么代理 loss 数值不一定等于负奖励？**

参考答案：代理 loss 是为了在当前 on-policy 采样点产生所需梯度而构造的，它不是期望奖励本身。

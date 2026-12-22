{
  "title": "DDPO（三）：两条轨迹、两步去噪的完整训练",
  "description": "用可手算的标量模型走完 rollout、reward、概率重算、梯度更新与数据复用，并讨论视频生成的计算成本。",
  "summary": "用可手算的标量模型走完 rollout、reward、概率重算、梯度更新与数据复用，并讨论视频生成的计算成本。",
  "date": "2026-12-22T16:00:00+08:00",
  "slug": "ddpo-3",
  "categories": [
    "基础"
  ],
  "tags": [
    "DDPO",
    "强化学习",
    "扩散模型",
    "视频生成",
    "PyTorch"
  ],
  "draft": false,
  "math": true,
  "collection": "ddpo",
  "episode": 3
}

前两篇已经推导了 DDPO 的 Policy Gradient 和带 Importance Sampling 的 PPO 代理损失。现在不增加新的数学工具，只通过一次真实可计算的训练迭代，把这些公式连接起来。

## 1 定义一个只有一个参数的去噪器

把高维 latent 简化为一个标量，条件和时间步暂时隐藏，定义

$$\mu_\theta(x)=\theta x,\qquad p_\theta(y\mid x)=\mathcal N(y;\theta x,1).$$

采样为 \(y=\theta x+z,\ z\sim\mathcal N(0,1)\)。这不是实际的 DDPM 网络，只是为了完整手算的高斯 policy。两步都使用教学方差 1；真实模型的 scheduler 可能对应不同方差。

初始参数 \(\theta_{\rm old}=\theta=1\)。生成两条轨迹，每条两步。

### 轨迹 A

设初始噪声为 1，两次采样残差均为 \(+0.5\)。

$$x_2^A=1,\quad x_1^A=1\times1+0.5=1.5,\quad x_0^A=1\times1.5+0.5=2.$$

### 轨迹 B

设初始噪声为 2，两次采样残差均为 \(-0.5\)。

$$x_2^B=2,\quad x_1^B=1\times2-0.5=1.5,\quad x_0^B=1\times1.5-0.5=1.$$

注意，两条轨迹中 \(x_1\) 恰好相同，但下一步的随机 action 可以不同。

## 2 Rollout：保存临时训练记录

一步高斯 action 的 log probability 为

$$\log p_\theta(y\mid x)=-\frac12(y-\theta x)^2-\frac12\log(2\pi).$$

由于四个采样残差的绝对值恰好都是 0.5，所以四个旧 log probability 都为 \(-0.125-0.9189385\approx-1.04394\)。

假设终点评价器为轨迹 A 给出 reward 3，为 B 给出 reward 1。为了演示，将 reward 减去平均值 2 得到 Advantage \(+1,-1\)。完整记录为：

| 轨迹与步 | 输入 \(x\) | 已采样 action \(y\) | Old log prob | Advantage |
| --- | ---: | ---: | ---: | ---: |
| A 第一步 | 1 | 1.5 | -1.04394 | +1 |
| A 第二步 | 1.5 | 2 | -1.04394 | +1 |
| B 第一步 | 2 | 1.5 | -1.04394 | -1 |
| B 第二步 | 1.5 | 1 | -1.04394 | -1 |

这张表是接下来更新模型的全部直接监督数据（真正的网络还需要存储时间步、条件以及求密度所需的其他 sampler 信息）。

它可以视为一个只有四条训练记录的临时数据集。终点奖励贯穿同条轨迹的全部去噪步骤。

## 3 为什么需要重新前向？

Rollout 通常在无梯度模式下执行：

~~~python
with torch.no_grad():
    mu = model(x_t, t, condition)
    x_prev = mu + sigma * torch.randn_like(mu)
    old_log_prob = gaussian_log_prob(x_prev, mu, sigma)
~~~

保存的旧概率是一个数值，没有用于训练的计算图。训练时固定已保存的输入、action 和 old log probability，重新调用当前网络：

~~~python
mu = model(saved_x_t, saved_t, saved_condition)
new_log_prob = gaussian_log_prob(saved_x_prev, mu, sigma)
ratio = (new_log_prob - saved_old_log_prob).exp()
~~~

即使还没有修改参数，重新计算出的数值与旧值一模一样，这次仍然建立了当前参数的计算图。后续就能对 log probability 求导。

关键区别：

- 不重新抽取采样噪声。
- 不重新生成中间 latent。
- 不重新加噪，也不把模型自己生成的终点当成新的干净数据。
- 评估的是当前模型产生先前那个固定 action 的密度。

如果只做一次更新，并且合理地保留 rollout 的逐步似然计算图、将采样动作视为固定值，那么未必需要重新前向。但保存完整视频 rollout 的图通常十分昂贵；参数一旦更新，为了复用数据就必须以新参数重新评估概率。

## 4 第一次更新：Loss 为零、梯度不为零

在 \(\theta=1\) 时，四条记录的 ratio 都等于 1。使用 \(\mathcal L=-A\rho\)，每条样本的 loss 分别为 \(-1,-1,+1,+1\)，平均 loss 是 0。clipping 此时不产生影响。

逐条计算真正的梯度。对标量高斯有：

$$\frac{\partial\log p_\theta(y\mid x)}{\partial\theta}=(y-\theta x)x.$$

由于在第一次计算梯度时 ratio=1，所以每条记录的 loss 梯度为 \(-A(y-\theta x)x\)。

| 记录 | 残差 \(y-\theta x\) | log prob 梯度 | Loss 梯度 |
| --- | ---: | ---: | ---: |
| A 第一步 | 0.5 | 0.5 | -0.5 |
| A 第二步 | 0.5 | 0.75 | -0.75 |
| B 第一步 | -0.5 | -1 | -1 |
| B 第二步 | -0.5 | -0.75 | -0.75 |

取平均：

$$\frac{\partial\mathcal L}{\partial\theta}=\frac{-0.5-0.75-1-0.75}{4}=-0.75.$$

这里使用教学用 SGD，学习率取 0.1。梯度下降后

$$\theta_{\rm new}=1-0.1\times(-0.75)=1.075.$$

不是 loss 数值决定更新，而是 loss 对当前参数的导数决定更新。

## 5 第二次更新：为什么复用的是同一批 latent？

此时不再重新 rollout，也不再评价终点奖励。还是使用第 2 节的四条记录，只将模型换成 \(\theta=1.075\)。

例如 A 第一步，输入仍然为 1，action 仍然为 1.5。只是当前预测均值变为 1.075。

$$\rho_{A,2}=\exp\left(\frac{(1.5-1)^2-(1.5-1.075)^2}{2}\right)\approx1.0353.$$

其余三步同理：

| 记录 | 当前均值 | 固定 action | Ratio（约） |
| --- | ---: | ---: | ---: |
| A 第一步 | 1.075 | 1.5 | 1.0353 |
| A 第二步 | 1.6125 | 2 | 1.0512 |
| B 第一步 | 2.15 | 1.5 | 0.9174 |
| B 第二步 | 1.6125 | 1 | 0.9393 |

两个正 Advantage action 的密度提高，两个负 Advantage action 的密度降低。以教学 clipping 区间 \([0.8,1.2]\) 为例，四个 ratio 此时都处于区间内，可以继续计算代理损失、反传并更新。

这种复用会持续预先设定的 inner epochs。随后使用最新参数重新 rollout，获得新轨迹和新奖励，同时将旧 policy 的记录刷新为最新 rollout 对应的 policy。

| 一轮 rollout 内的数据 | 是否变化 |
| --- | --- |
| 初始噪声、全部中间 latent 与终点 | 固定 |
| Reward / Advantage | 固定 |
| Old log probability | 固定 |
| 模型参数 | 每次 optimizer step 变化 |
| New log probability 与 ratio | 依照当前参数重新前向计算 |

每次重新 rollout 后的第一次更新前，ratio 又重置到 1。

## 6 一次参数更新到底平均哪些 Loss？

两条轨迹、两步去噪有四条记录，完整 batch 的 PPO 损失是四个单步损失的平均。推广到 \(G\) 条等长轨迹、\(T\) 个去噪步：

$$\mathcal L=\frac1{GT}\sum_{i=1}^{G}\sum_{t=1}^{T}\mathcal L_{i,t}^{\rm PPO}.$$

对普通非自回归扩散模型，每条记录对应的输入 latent、条件和采样动作已经固定，可以独立进行前向和反向。实际训练通常打乱或分批取出记录，使用梯度累积或多个 mini-batch，而不是将巨大 batch 一次放入显存。

如果是具有历史缓存或自回归条件的模型，记录还必须包含相应历史信息，或者在计算中正确重建它；不能机械地只保存当前输入 latent 就认为训练样本已完整。

没有 IS 的 SF 版本需要固定参数，累积完整的 on-policy 梯度后执行一次 optimizer step，再 rollout。有 IS 的版本允许复用这一批数据进行若干次 optimizer step，使用 ratio 与 clipping 来限制局部更新。

下面是一个忽略 mixed precision、分布式通信、scheduler 具体调用、模型模式管理的示意训练循环：

~~~python
# G 条轨迹，每条 T 步；log_prob 为每个 action 的联合对数密度
for outer in range(num_rollout_rounds):
    with torch.no_grad():
        records = rollout_and_store(model, conditions, sampler)
        rewards = evaluate(records.final_samples)
        advantages = compute_advantages(rewards)
        records.assign_per_trajectory_advantages(advantages)

    for inner in range(inner_epochs):
        for batch in records.minibatches(shuffle=True):
            # 使用确定的旧 action，不再重新采样
            mu, sigma = transition_parameters(
                model, batch.x_t, batch.t, batch.condition
            )
            new_log_prob = gaussian_log_prob(
                batch.x_prev.detach(), mu, sigma
            )
            ratio = (new_log_prob - batch.old_log_prob.detach()).exp()
            advantage = batch.advantage.detach()
            unclipped = ratio * advantage
            clipped = ratio.clamp(1 - eps, 1 + eps) * advantage
            loss = -torch.minimum(unclipped, clipped).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
~~~

其中 rollout 与训练必须使用一致的采样规则、方差、条件处理及 log probability 规约。高维 latent 的精确联合高斯对数密度应对各元素求和；一些工程实现使用每维平均等缩放变体以控制数值范围，不能再直接把这种缩放比值当成未缩放的精确联合密度比。相关超参数也需要随实现定义核对。

## 7 对视频生成模型，成本与局限是什么？

假设生成 \(G=16\) 个视频，每个去噪 50 步，则共 800 条单步训练记录。一次 rollout 大致需要这些步骤的采样前向（可批量并行），还需要奖励计算；训练时再为这些记录进行新的前向与反向。同一批数据复用多次减少了相对于每次更新都重新 rollout 的采样开销，但不会消除训练前向和反向成本。

视频模型还需考虑：

- **Rollout 成本**：视频时空 token 较多；VAE 解码和奖励模型也可能昂贵。
- **存储成本**：需要缓存多步高维 latent、条件与旧密度，以及自回归模型需要的历史信息。
- **梯度方差与信用分配**：整条去噪轨迹共享最终奖励，难以区分哪个动作真正造成了改善。
- **分布覆盖**：高质量候选如果在现有分布下极少出现，有限 rollout 无法凭空提供该轨迹的直接监督。参数共享和泛化意味着这不是一个简单的硬性质量上限。
- **Few-step distillation**：如果已蒸馏模型使用确定性 ODE，普通高斯 transition density 在零方差处不适用。直接增加随机性又可能改变已经学好的生成分布，需要专门设计。后续 Flow-GRPO 等研究将确定性的流匹配采样转换为带随机性的 SDE 采样，但能否直接用于特定 few-step 蒸馏模型仍需验证。

DDPO 的价值在于能够直接围绕不可微奖励优化生成结果，同时避免端到端保留完整去噪轨迹的计算图。而它能改善多少，既取决于 reward 是否有效，也取决于采样覆盖和优化稳定性。

## 参考资料

- Black et al., [Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301), ICLR 2024。
- 后续阅读：[Diffusion Model Alignment Using Direct Preference Optimization](https://arxiv.org/abs/2311.12908) 与 [Flow-GRPO](https://arxiv.org/abs/2505.05470)。

## 小结与自检

**DDPO 的完整流程：** 生成并记录去噪轨迹 → 评价最终样本 → 固定旧记录并重新计算当前 policy 的概率 → 通过 Advantage、ratio 和 clipping 构造代理 loss → 更新若干次后重新 rollout。

**问题 1：训练阶段会重新采样中间 latent 吗？**

参考答案：不会。一个 inner loop 内动作和输入 latent 是固定的，重新前向仅计算当前模型产生这些既定动作的密度。

**问题 2：第一次更新前 loss 为 0，怎样手算出梯度 -0.75？**

参考答案：分别计算四个 \(-A(y-\theta x)x\)，得到 -0.5、-0.75、-1、-0.75，取平均为 -0.75。

**问题 3：如果没有 Importance Sampling，还能复用同一批数据执行多个 optimizer step 吗？**

参考答案：可以做梯度累积；但在参数改变后，旧数据已经不是当前 policy 的样本，再直接重复 SF 更新不再是严格的 on-policy 估计。

**问题 4：相对于 DDPO-SF，IS 的价值从什么时候开始发挥？**

参考答案：每轮 rollout 后首次计算梯度时，新旧模型完全相同、ratio 等于 1，两个局部梯度一致。从后续参数更新开始，ratio 才用于校正新旧 policy 的 action 密度变化。

**问题 5：强化学习是否一定能解决已蒸馏模型的画质问题？**

参考答案：不一定。奖励准确性、模型能力、候选覆盖、随机采样策略和优化稳定性都会限制效果。应把 DDPO 看作优化任务相关奖励的一种方法，而不是保证画质提升的通用工具。

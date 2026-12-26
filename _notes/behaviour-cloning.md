---
# Nothing between these dashes is shown on the page.
# To hide this page from the site, add a line: published: false
title: "Behaviour Cloning"
summary: "A common way to train robots: learning from data"
topic: "Behaviour cloning"
art: behaviour-cloning
theme: forest
icons: [Expert, Observation, Action, Policy]
updated: 2026-12-25
---
Online exploration can be costly and unsafe, and reward design is task-specific and hard to get exactly right. Training also needs reliable resets, which complicates reinforcement learning at scale. **Behaviour cloning** (BC) mitigates this by framing control as an imitation learning problem. The idea is that by learning from expert demonstrations, robots are learning the objectives and preferences implicitly encoded in the data.

<div class="box orange" markdown="1">

**Note:** Imitation learning is the umbrella term for any methods that learn from expert demonstrations. Behaviour cloning is the most direct and simplest method of imitation learning, although it is often used interchangeably. 


</div>

BC learns the mapping from observations to actions and it can be viewed as a supervised learning problem. Formally, it learns the mapping: $$f: \mathcal{O} \to \mathcal{A}, a_t=f(o_t)$$ by solving:

$$\min_f \mathbb{E}_{(o_t, a_t)\sim p(\cdot)}\mathcal{L}(a_t, f(o_t))$$

## Failure Mode 1: Multimodality
Naive BC (point-estimate BC) fits a deterministic policy by regression:

$$\min_\theta \; \mathbb{E}_{(o,a)\sim\mathcal{D}}\,\|a - f_\theta(o)\|^2$$

For the same observation $$o$$, there might be multiple possible actions that a robot can take. However, using the objective above will produce the mean of these actions. Multimodality becomes necessary when we have more demonstrations and missing information, meaning when there are hidden factors affecting the action that are not in $$o$$. 

### Gaussian Mixture
One way is to simply model multiple peaks.

$$\pi_\theta(a\mid o) = \sum_{k=1}^K w_k(o)\,\mathcal{N}\big(a;\,\mu_k(o),\,\Sigma_k(o)\big), \qquad \sum_k w_k(o)=1$$

The network outputs the weights, means and covariances. With $$K=1$$ and fixed covariance, it reduces to MSE regression. Since the sum is finite, the loss is computable:

$$\mathcal{L} = -\log\sum_{k=1}^K w_k(o)\,\mathcal{N}\big(a;\,\mu_k(o),\,\Sigma_k(o)\big)$$

The trained network gives $$K$$ Gaussian bumps for the current $$o$$, plus a weight $$w_k$$ for each bump. We then choose $$k$$ at random and sample the action from that Gaussian, $$a\sim\mathcal{N}\big(\mu_k(o),\,\Sigma_k(o)\big)$$.

Using Gaussian mixtures is fast and simple. However, it works when there are only a few modes, and it doesn't scale to long, high-dimensional action chunks, where the number of modes can grow exponentially.


### Discretized Actions

Discretized actions turn action prediction into a classification problem. If the action is one-dimensional, we can split the range of the action into bins. The network outputs a probability of each bin through a softmax:

$$\pi_\theta(a = b\mid o), \qquad \sum_{b=1}^B \pi_\theta(a=b\mid o) = 1$$

Training is ordinary classification:

$$\mathcal{L} = -\log\pi_\theta(b^*\mid o)$$

If the action is multi-dimensional, we can chain them with:

$$\pi_\theta(a\mid o) = \pi_\theta(a_1\mid o)\;\pi_\theta(a_2\mid o,a_1)\;\cdots\;\pi_\theta(a_d\mid o,a_{1:d-1})= \prod_{j=1}^d \pi_\theta(a_j\mid o,\,a_{1:j-1})$$

The loss is cross-entropy, summed over multiple dimensions:

$$\mathcal{L} = -\sum_{j=1}^d \log\pi_\theta(a_j\mid o,\,a_{1:j-1})$$

This is the same form as a language model's loss, which is why VLAs like [RT-2](https://arxiv.org/abs/2307.15818) and [OpenVLA](https://arxiv.org/abs/2406.09246) can treat actions as tokens. Here, precision is capped by bin width, and generation is sequential, so long, high-dimensional action chunks are slow.

### Variational Auto-Encoders (VAE)
[VAE](https://arxiv.org/abs/1312.6114) uses an unobservable latent variable $$z$$, and it learns the mean, $$\mu^*(o,z) = \mathbb{E}[a\mid o,z]$$. If $$z$$ is "left", this averages over all left actions, which is what we want. Intuitively, $$z$$ encodes what varies between data points that is not observed, such as whether a particular demonstration goes left or right. Formally, VAE models the action distribution as:

$$p_\theta(a_i\mid o_i) = \int p_\theta(a_i\mid o_i, z)\,p(z)\,dz$$

$$p_\theta(a_i\mid o_i, z)$$ is referred to as the decoder. $$z$$ can be understood as some high-level representation of the task being performed by a human. 

We still want the maximum likelihood, so substituting this, we obtain:

$$\max_\theta \; \sum_{i=1}^N \log \underbrace{\int p_\theta(a_i\mid o_i, z)\,p(z)\,dz}_{p_\theta(a_i\mid o_i)}$$

We now have the right objective, but we can't compute it or its gradient because it needs running the decoder on every possible $$z$$. So we replace it with something we can compute (Evidence LOwer Bound or ELBO), and it is never larger than the true objective:

$$\text{ELBO}_i(\theta,\phi) \;\le\; \log p_\theta(a_i\mid o_i)$$

We then use that as the objective instead. 

$$\max_{\theta,\phi} \; \sum_{i=1}^N \text{ELBO}_i(\theta,\phi)$$


<div class="box orange" markdown="1">

**Deriving ELBO**

We start with: 

$$\log p_\theta(x\mid o) = \log \int p_\theta(x\mid z, o)\,p(z)\,dz$$

We multiply by $$q(z)/q(z)$$ because we want to sample $$z$$ from the encoder. 

$$= \log \int q(z)\,\frac{p_\theta(x\mid z, o)\,p(z)}{q(z)}\,dz$$

An integral of $$q(z)$$ times something is the average of that something under $$q$$, which is just the expectation:

$$= \log \mathbb{E}_{z\sim q}\left[\frac{p_\theta(x\mid z, o)\,p(z)}{q(z)}\right]$$

Using Jensen's inequality, the log of an average is at least the average of the logs:

$$\ge\; \mathbb{E}_{z\sim q}\left[\log\frac{p_\theta(x\mid z, o)\,p(z)}{q(z)}\right]$$

The log of a product splits into a sum nicely:

$$= \mathbb{E}_{z\sim q}\big[\log p_\theta(x\mid z, o)\big] + \mathbb{E}_{z\sim q}\left[\log\frac{p(z)}{q(z)}\right]$$

The second term is, by definition, $$-D_{KL}(q\,\|\,p(z))$$:

$$\log p_\theta(x\mid o) \;\ge\; \mathbb{E}_{z\sim q_\phi(z\mid x, o)}\big[\log p_\theta(x\mid z, o)\big] - D_{KL}\big(q_\phi(z\mid x, o)\,\|\,p(z)\big)$$

</div>

So now, we have:

$$\text{ELBO} = \underbrace{\mathbb{E}_{q_\phi(z\mid x, o)}[\log p_\theta(x\mid z, o)]}_{\text{reconstruct } x \text{ from } z} - \underbrace{D_{KL}\big(q_\phi(z\mid x, o)\,\|\,p(z)\big)}_{\text{stay close to the prior}}$$

Encoder (data to latent):

$$q_\phi(z\mid x, o) = \mathcal{N}\big(z;\;\mu_\phi(x, o),\;\mathrm{diag}(\sigma_\phi^2(x, o))\big)$$

Decoder (latent to data):

$$p_\theta(x\mid z, o) = \mathcal{N}\big(x;\;\mu_\theta(z, o),\;s^2 I\big)$$

Prior (fixed, no network):

$$p(z) = \mathcal{N}(z;\;0,\;I)$$

Training: Sample $$\varepsilon\sim\mathcal{N}(0,I)$$ and set $$z = \mu_\phi(x, o) + \sigma_\phi(x, o)\odot\varepsilon$$, so gradients reach the encoder. Then minimize the negative ELBO:

$$\mathcal{L}(\theta,\phi) = \frac{1}{2s^2}\|x-\mu_\theta(z, o)\|^2 + \frac{1}{2}\sum_j\big(\mu_{\phi,j}^2+\sigma_{\phi,j}^2-\log\sigma_{\phi,j}^2-1\big)$$

Generation: Discard the encoder. Sample $$z\sim p(z)$$ and decode it.

VAE is one-pass and continuous, but it is weaker at keeping modes separate. 

### Diffusion 
A VAE decoder turns $$z$$ into an action in a single pass. [Diffusion](https://arxiv.org/abs/2006.11239) does this gradually through a process called denoising. In the forward process, we gradually add noise:

$$q(x_t\mid x_{t-1}) = \mathcal{N}\big(x_t;\,\sqrt{\alpha_t}\,x_{t-1},\,(1-\alpha_t)I\big)$$

Adding Gaussian noise repeatedly is the same as adding it once with the right equation. With $$\bar\alpha_t = \prod_{s=1}^t\alpha_s$$:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\;\varepsilon, \qquad \varepsilon\sim\mathcal{N}(0,I)$$

In the reverse process, we go from $$x_t$$ to $$x_{t-1}$$. For small steps, this reversal is approximately Gaussian, so we model it as one:

$$p_\theta(x_{t-1}\mid x_t, o) = \mathcal{N}\big(x_{t-1};\,\mu_\theta(x_t, t, o),\,\sigma_t^2I\big)$$

We train the network to predict the noise added:

$$\min_\theta\;\mathbb{E}_{(x_0,\,o),\,t,\,\varepsilon}\big\|\varepsilon-\varepsilon_\theta(x_t, t, o)\big\|^2$$

In summary, we take an action, add random noise, then ask the network to predict the added noise. Each step is a simple Gaussian, but many of them chained together can produce a very complex distribution. Different random starts, plus the noise added along the way, end up in different modes.

### Flow Matching

[Flow matching](https://arxiv.org/abs/2210.02747) also moves from noise to data gradually, but each noise–data pair is joined by a straight line.

It first picks a noise sample $$\varepsilon\sim\mathcal{N}(0,I)$$ and a data point $$x$$, and connects them with a straight line:

$$x_t = (1-t)\,\varepsilon + t\,x, \qquad t\in[0,1]$$

This plays the role of diffusion's forward process. We differentiate with respect to $$t$$:

$$\frac{dx_t}{dt} = x - \varepsilon$$

The network is trained to predict the velocity:

$$\min_\theta\;\mathbb{E}_{(x,\,o),\,\varepsilon,\,t}\big\|v_\theta(x_t, t, o)-(x-\varepsilon)\big\|^2$$

We generate by integrating the velocity:

$$x_{t+\Delta t} = x_t + \Delta t\;v_\theta(x_t, t, o)$$

## Failure Mode 2: Compounding Errors
In control, the action taken affects what happens next:

$$o_t \;\to\; a_t\sim\pi_\theta(\cdot\mid o_t) \;\to\; o_{t+1} \;\to\; \cdots$$

The policy trains on observations from the expert, but runs on observations from itself:

$$\underbrace{o\sim p_{\text{expert}}(o)}_{\text{training}} \qquad\ne\qquad \underbrace{o\sim p_{\pi_\theta}(o)}_{\text{deployment}}$$

A small error leads to a slightly unfamiliar state, where the policy is less accurate, so it drifts further. This is called distribution shift (or covariate shift).

Suppose the policy makes a mistake with probability at most $$\epsilon$$ per step on expert states, each step costs between 0 and 1, and the task lasts $$T$$ steps. In the worst case, the policy never recovers from its first mistake. If that happens at step $$t$$, it can pay the full cost for all the remaining $$T-t+1$$ steps. The chance of the first mistake falling at step $$t$$ is at most $$\epsilon$$, so the extra cost is at most

$$\sum_{t=1}^{T}\epsilon\,(T-t+1) = \epsilon\,\frac{T(T+1)}{2} = O(\epsilon T^2)$$

### Action Chunking
Action chunking predicts $$k$$ actions at once, so there are fewer decisions for error accumulation:

$$\pi_\theta(a_{t:t+k-1}\mid o_t)$$

The tradeoff is less reactivity. The robot doesn't respond to observations that happen within a chunk. Some methods to address this include **receding horizon** ([Diffusion Policy](https://arxiv.org/abs/2303.04137)), which predicts $$k$$ actions, but executes only the first $$h<k$$. Another method is **temporal ensembling** ([ACT](https://arxiv.org/abs/2304.13705)), which predicts a chunk at every step, then takes a weighted average.

### DAgger

[DAgger](https://arxiv.org/abs/1011.0686) addresses distribution shift by adding the states visited by the policy to the training data. It first trains a policy with ordinary BC, runs the policy and records the states it visits. Then, the expert decides the right action to add to the training data. 

BC minimizes the error on expert states:

$$\mathbb{E}_{o\sim p_{\text{expert}}}\big[\mathcal{L}(\pi_\theta,o)\big]$$

Over the iterations, DAgger moves the training distribution toward the states the policy itself visits:

$$\mathbb{E}_{o\sim p_{\pi_\theta}}\big[\mathcal{L}(\pi_\theta,o)\big]$$

One limitation of DAgger is that it needs the expert. If the expert is a planner or a policy with privileged information in simulation, labels are cheap. This is why DAgger is popular in driving simulators and for training legged robots. 


### DART
[DART](https://arxiv.org/abs/1703.09327) disturbs the actions in the expert demonstrations. The sequence becomes:

$$o_t \;\to\; a_t \text{ (stored)} \;\to\; \underbrace{a_t+\xi_t}_{\text{executed}} \;\to\; o_{t+1} \text{ (off course)} \;\to\; a_{t+1} \text{ (a correction, stored)}$$

The noise needs to reflect the mistakes the trained policy will make, so the expert visits the states the policy would drift into. DART estimates this from the policy's error on held-out demonstrations:

$$\Sigma \approx \mathbb{E}_{o}\Big[\big(\pi_\theta(o)-\pi_{\text{expert}}(o)\big)\big(\pi_\theta(o)-\pi_{\text{expert}}(o)\big)^\top\Big]$$

It then rescales this to match the error expected of the final policy. 

## Other Limitations of BC

### Causal Confusion
The policy can find the right action, but for the wrong reason. For example, a policy can learn to brake when there is a pedestrian, which correctly learns the cause, or it can also learn to brake when the brake light is on.

$$\pi_1(a\mid c) \quad\text{(brake for the pedestrian)} \qquad \pi_2(a\mid n) \quad\text{(brake if the light is already on)}$$

BC only scores how well $$a$$ is predicted, so it can't tell them apart. But when the policy runs, $$n$$ is caused by its own past actions. $$\pi_2$$ never brakes, because the light never comes on.

### Partial Observability
If the expert acts on some observation $$s$$, but only $$o$$ is observable, the best BC can do is average over what's hidden:

$$\pi^*(a\mid o) = \int \pi_{\text{expert}}(a\mid s)\,p(s\mid o)\,ds$$

The natural fix is to include history, $$\pi_\theta(a_t\mid o_{t-h:t})$$. Expert actions change slowly, so history reveals the previous action, and "repeat what I just did" becomes an excellent shortcut:

$$a_t \approx a_{t-1}$$

This is known as the [copycat problem](https://arxiv.org/abs/2010.14876).

### What is Good Behaviour?

BC's objective is to make the policy match the expert:

$$D_{KL}\big(\pi_{\text{expert}}\,\|\,\pi_\theta\big)=0 \iff \pi_\theta=\pi_{\text{expert}}$$

The expert's habits and mistakes are copied as faithfully as their skill. The policy is not incentivized to do better than the expert. To go further, we need a signal for how good an outcome is, a reward:

$$\max_\theta\;\mathbb{E}_{\tau\sim\pi_\theta}\Big[\sum_t r(s_t,a_t)\Big]$$

And that is reinforcement learning.

## When to Use BC
BC has many common uses. We can collect demonstrations of one task, train with BC, and deploy. This is the classical use, typical of ACT and Diffusion Policy in manipulation. BC is also used to train generalist policies, where one model is trained on many tasks and robots, then fine-tuned on new tasks with fewer demonstrations. This is how VLAs such as OpenVLA and [$$\pi_0$$](https://arxiv.org/abs/2410.24164) are trained. RL from scratch has to stumble on success. Starting from a BC policy is common, and RL is used to improve it. The BC loss is often kept as a regularizer. 

In manipulation, the main approach is to use BC on teleoperated demonstrations. In autonomous driving, methods typically start with BC from driving logs, then RL, planning or rules. The trend now is using BC as a capable starting policy, and then RL or human corrections to improve it.

## Further Reading

**Generating actions**

- Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114), 2013
- Ho, Jain and Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), 2022
- Liu, Gong and Liu, [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003), 2022

**Compounding errors**

- Ross and Bagnell, [Efficient Reductions for Imitation Learning](https://proceedings.mlr.press/v9/ross10a.html), AISTATS 2010 (the quadratic bound)
- Ross, Gordon and Bagnell, [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686), AISTATS 2011 (DAgger)
- Laskey et al., [DART: Noise Injection for Robust Imitation Learning](https://arxiv.org/abs/1703.09327), CoRL 2017

**Causal confusion and history**

- de Haan, Jayaraman and Levine, [Causal Confusion in Imitation Learning](https://arxiv.org/abs/1905.11979), NeurIPS 2019
- Wen et al., [Fighting Copycat Agents in Behavioral Cloning from Observation Histories](https://arxiv.org/abs/2010.14876), NeurIPS 2020

**Robot policies trained with BC**

- Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705), RSS 2023 (ACT)
- Chi et al., [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137), RSS 2023
- Brohan et al., [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818), 2023
- Kim et al., [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246), CoRL 2024
- Black et al., [$$\pi_0$$: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164), RSS 2025

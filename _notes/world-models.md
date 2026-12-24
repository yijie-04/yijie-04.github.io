---
# Nothing between these dashes is shown on the page.
# To hide this note from the site, add a line: published: false
# Equations: $$z_{t+1} = d(z_t, a_t)$$ works in a sentence. Put it on its own line, with blank
# lines around it, for a centred equation.
# Every quoted block below is a question for you. Replace it with your answer.
title: "World Models"
summary: "What do we imagine about the future?"
topic: World models
art: world-models
theme: klein
icons: [State, Observation, Value, Embedding]
updated: 2026-12-12
# Sends old links here.
redirect_from: /notes/world-models/
---

<div class="box red" markdown="1">

**Disclaimer**: Here we are concerned with the model-based reinforcement learning (MBRL) / control view of a world model, often called a latent dynamics model. This is different from generative world models (Genie, Sora-style video models, NVIDIA Cosmos, GAIA-1).


</div>


A **world model** is a learned model that predicts how the environment responds given the current state and an action. 

In a fully observable Markov decision process (MDP), the world model is a learned transition and reward function. 

$$\hat s_{t+1} \sim \hat T_\theta(\cdot \mid s_t, a_t), \qquad \hat r_t \sim \hat R_\theta(\cdot \mid s_t, a_t)$$

The learned transition function is equivalent to a dynamics model in MBRL. So far we have assumed the agent gets a clean state $$s_t$$. Real agents usually get high-dimensional state input, such as images. This puts us in the partially observable case, formally defined as a POMDP, and we have to estimate $$s_t$$. We can replace $$s_t$$ with a learned latent $$z_t$$, computed from the history by an encoder, which mirrors the belief update:

$$z_t = e_\phi(z_{t-1}, a_{t-1}, o_t)$$

Now, we rewrite the world model with $$z$$ in place of $$s$$. 

$$\hat z_{t+1} \sim f_\theta(\cdot \mid z_t, a_t), \qquad \hat r_t \sim \hat R_\theta(\cdot \mid z_t, a_t)$$

<div class="box blue" markdown="1">

In a POMDP, a world model is a tuple $$(e_\phi, f_\theta, \hat R_\theta, [\hat\Omega_\psi])$$:

Encoder: $$z_t = e_\phi(z_{t-1}, a_{t-1}, o_t)$$

Latent dynamics: $$\hat z_{t+1} \sim f_\theta(\cdot \mid z_t, a_t)$$

Reward: $$\hat r_t \sim \hat R_\theta(\cdot \mid z_t, a_t)$$

Optionally an observation decoder: $$\hat o_t \sim \hat\Omega_\psi(\cdot \mid z_t)$$

</div>

## Planning with a World Model
We can use a world model for planning. At the current state $$s_t$$, we can imagine many possible action sequences of length $$H$$ and score each one with the world model. Then, we can roll the sequence forward:

$$\hat s_0 = s_t, \qquad \hat s_{k+1} \sim \hat T_\theta(\cdot \mid \hat s_k, a_k), \qquad \hat r_k \sim \hat R_\theta(\cdot \mid \hat s_k, a_k)$$

The score is the predicted return: 

$$J(a_{0:H-1}) = \mathbb{E}\left[\sum_{k=0}^{H-1} \gamma^k \hat r_k\right]$$

Then, we can pick the action sequence that gives the maximum predicted return, execute the first action of the sequence, observe the next real state, and plan again. This is **model predictive control (MPC)**. Replanning at every step allows us to correct for mistakes once real observations come in.

One limitation is that $$J$$ only looks at a fixed number of steps ahead. A fix is to add a learned value function at the end of the sequence:

$$J(a_{0:H-1}) = \mathbb{E}\left[\sum_{k=0}^{H-1} \gamma^k \hat r_k + \gamma^H\, V(\hat s_H)\right]$$

The model handles the near future and $$V$$ summarizes what comes after. This is the core idea of TD-MPC.

## Learning a Policy in Imagination

We've seen that we can use a world model for planning at each step. A second way to use a world model is as a simulator to train a policy $$\pi(a \mid s)$$. We can start from real states $$s$$ in our data, roll out imagined trajectories with $$\pi$$, $$\hat T_\theta$$ and $$\hat R_\theta$$, and update $$\pi$$ (and a value function) on the imagined data with any RL method.

At test time, we just run the policy $$\pi$$, without search. This is Sutton's Dyna (1990), and it's the foundation of Dreamer.


## The Compounding Error Problem

The model is never exact. Suppose a deterministic model has one-step error at most $$\epsilon$$, 

$$\lVert \hat F(s, a) - F(s, a) \rVert \le \epsilon$$

and the true dynamics are $$L$$-Lipschitz: $$\lVert F(s, a) - F(s', a) \rVert \le L \lVert s - s' \rVert$$. Let $$e_k = \lVert \hat s_k - s_k \rVert$$ be the error after $$k$$ imagined steps, starting from $$e_0 = 0$$. Then

$$e_{k+1} = \lVert \hat F(\hat s_k, a_k) - F(s_k, a_k) \rVert \le \underbrace{\lVert \hat F(\hat s_k, a_k) - F(\hat s_k, a_k) \rVert}_{\le\, \epsilon} + \underbrace{\lVert F(\hat s_k, a_k) - F(s_k, a_k) \rVert}_{\le\, L e_k}$$

So $$e_{k+1} \le \epsilon + L e_k$$. Unrolling the recursion:

$$e_H \le \epsilon \sum_{k=0}^{H-1} L^k = \epsilon\, \frac{L^H - 1}{L - 1}.$$

When $$L > 1$$, the error grows exponentially with the horizon. This is why methods either keep $$H$$ short and rely on a value function (TD-MPC) or replan often (MPC).

## The Family of World Models
Under the MBRL view, a useful way to group world models is by what the model is trained to predict, or in other words, what losses are used in training:

$$\mathcal{L} = \lambda_{o}\, \mathcal{L}_{\text{recon}} + \lambda_{r}\, \mathcal{L}_{\text{reward}} + \lambda_{V}\, \mathcal{L}_{\text{value}} + \lambda_{z}\, \mathcal{L}_{\text{latent}}$$

### <span class="icon state"></span> Family 0: Explicit State Models (No Encoder)

If the state is given (joint angles, positions), the model learns $$\hat T_\theta(s' \mid s, a)$$ and $$\hat R_\theta(r \mid s, a)$$ directly. The main concern is model exploitation: the planner or policy finds actions where the model is wrong and overly optimistic. So these methods focus on uncertainty:

| Method | Paper | Authors | Venue | Dynamics model | Uncertainty | How it acts | Link |
|---|---|---|---|---|---|---|---|
| PILCO | PILCO: A Model-Based and Data-Efficient Approach to Policy Search | Deisenroth & Rasmussen | ICML 2011 | Gaussian process | GP posterior variance | Policy optimized by analytic gradients through the model | — |
| PETS | Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models | Chua, Calandra, McAllister & Levine | NeurIPS 2018 | Ensemble of probabilistic neural networks | Ensemble disagreement + predicted variance | MPC with CEM planning | [arXiv:1805.12114](https://arxiv.org/abs/1805.12114) |
| MBPO | When to Trust Your Model: Model-Based Policy Optimization | Janner, Fu, Zhang & Levine | NeurIPS 2019 | Ensemble of probabilistic neural networks | Ensemble disagreement + predicted variance | Policy (SAC) trained on short imagined rollouts (Dyna-style) | [arXiv:1906.08253](https://arxiv.org/abs/1906.08253) |

### <span class="icon observation"></span> Family 1: Reconstruction-based (observation-predictive)
$$z$$ is trained to reconstruct observations, plus reward. The idea is that a latent good enough to regenerate the observation contains everything that matters.

| Method | Paper | Authors | Venue | World model | Training signal | How it acts | Link |
|---|---|---|---|---|---|---|---|
| World Models | World Models | Ha & Schmidhuber | NeurIPS 2018 | VAE + MDN-RNN | Reconstruct frames; predict next latent | Small controller evolved with CMA-ES, partly inside the "dream" | [arXiv:1803.10122](https://arxiv.org/abs/1803.10122) |
| PlaNet | Learning Latent Dynamics for Planning from Pixels | Hafner et al. | ICML 2019 | RSSM (deterministic + stochastic latent) | Reconstruction + reward (ELBO) | MPC with CEM in latent space | [arXiv:1811.04551](https://arxiv.org/abs/1811.04551) |
| Dreamer | Dream to Control: Learning Behaviors by Latent Imagination | Hafner, Lillicrap, Ba & Norouzi | ICLR 2020 | RSSM | Reconstruction + reward (ELBO) | Actor-critic in imagination, gradients through the dynamics | [arXiv:1912.01603](https://arxiv.org/abs/1912.01603) |
| DreamerV2 | Mastering Atari with Discrete World Models | Hafner, Lillicrap, Norouzi & Ba | ICLR 2021 | RSSM with categorical latents | Reconstruction + reward; KL balancing | Actor-critic in imagination | [arXiv:2010.02193](https://arxiv.org/abs/2010.02193) |
| DreamerV3 | Mastering Diverse Domains through World Models | Hafner, Pasukonis, Ba & Lillicrap | arXiv 2023; Nature 2025 | RSSM with categorical latents | Reconstruction + reward + continue; symlog, free bits | Actor-critic in imagination; one fixed set of hyperparameters | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) |
| IRIS | Transformers are Sample-Efficient World Models | Micheli, Alonso & Fleuret | ICLR 2023 | Discrete autoencoder + autoregressive transformer | Reconstruction + token prediction + reward | Actor-critic in imagination | [arXiv:2209.00588](https://arxiv.org/abs/2209.00588) |
| STORM | STORM: Efficient Stochastic Transformer based World Models for Reinforcement Learning | Zhang et al. | NeurIPS 2023 | Categorical VAE + transformer | Reconstruction + reward | Actor-critic in imagination | [arXiv:2310.09615](https://arxiv.org/abs/2310.09615) |
| DIAMOND | Diffusion for World Modeling: Visual Details Matter in Atari | Alonso et al. | NeurIPS 2024 | Diffusion model in pixel space | Denoising next frame + reward | Actor-critic in imagination | [arXiv:2405.12399](https://arxiv.org/abs/2405.12399) |
| Dreamer 4 | Training Agents Inside of Scalable World Models | Hafner, Yan & Lillicrap | arXiv 2025 | Tokenizer + transformer dynamics | Masked autoencoding + shortcut forcing | RL in imagination, trained from offline data | [arXiv:2509.24527](https://arxiv.org/abs/2509.24527) |

### <span class="icon value"></span> Family 2: Value-equivalent (decision-aware)
There is no decoder. $$z$$ is trained to predict what matters for decisions: reward, value, and sometimes the policy. The idea is that two worlds with the same values are equivalent for acting, so don't model anything else.

| Method | Paper | Authors | Venue | World model | Training signal | How it acts | Link |
|---|---|---|---|---|---|---|---|
| VPN | Value Prediction Network | Oh, Singh & Lee | NeurIPS 2017 | Latent dynamics, no decoder | Reward + value + discount | Short lookahead planning | [arXiv:1707.03497](https://arxiv.org/abs/1707.03497) |
| MuZero | Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model | Schrittwieser et al. | Nature 2020 | Latent dynamics, no decoder | Reward + value + policy | Monte Carlo tree search | [arXiv:1911.08265](https://arxiv.org/abs/1911.08265) |
| EfficientZero | Mastering Atari Games with Limited Data | Ye, Liu, Kurutach, Abbeel & Gao | NeurIPS 2021 | MuZero + consistency loss | Reward + value + policy + latent consistency (hybrid with Family 3) | Monte Carlo tree search | [arXiv:2111.00210](https://arxiv.org/abs/2111.00210) |
| TD-MPC | Temporal Difference Learning for Model Predictive Control | Hansen, Wang & Su | ICML 2022 | TOLD: latent dynamics, no decoder | Reward + TD value + latent consistency | MPC (MPPI) + terminal Q | [arXiv:2203.04955](https://arxiv.org/abs/2203.04955) |
| TD-MPC2 | TD-MPC2: Scalable, Robust World Models for Continuous Control | Hansen, Su & Wang | ICLR 2024 | TOLD with SimNorm latents; Q ensemble | Reward + TD value + latent consistency | MPC (MPPI) + terminal Q; multi-task | [arXiv:2310.16828](https://arxiv.org/abs/2310.16828) |

### <span class="icon embedding"></span> Family 3: Self-predictive (latent prediction)
No decoder and no reward needed. $$z$$ is trained to predict the encoder's own embedding of future observations, with stop-gradients or EMA targets to prevent collapse. The idea is that predicting the future at the level of an embedding learns the world's structure while leaving out unpredictable detail.

| Method | Paper | Authors | Venue | World model | Training signal | How it acts | Link |
|---|---|---|---|---|---|---|---|
| SPR | Data-Efficient Reinforcement Learning with Self-Predictive Representations | Schwarzer et al. | ICLR 2021 | Latent dynamics as an auxiliary module | Predict future EMA-target embeddings | Model-free (Rainbow); the model only shapes the representation | [arXiv:2007.05929](https://arxiv.org/abs/2007.05929) |
| JEPA (concept) | A Path Towards Autonomous Machine Intelligence | LeCun | OpenReview 2022 | Position paper: joint-embedding predictive architecture | Predict in embedding space; avoid collapse | Planning by minimizing a cost in latent space | [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf) |
| DINO-WM | DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning | Zhou, Pan, LeCun & Pinto | arXiv 2024 | Frozen DINOv2 encoder + action-conditioned predictor | Predict future patch features | Planning (CEM / MPC) toward a goal image | [arXiv:2411.04983](https://arxiv.org/abs/2411.04983) |
| V-JEPA 2-AC | V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning | Assran et al. | arXiv 2025 | Frozen V-JEPA 2 encoder + action-conditioned predictor | Video pretraining by masked feature prediction, then action-conditioned prediction on robot data | Planning (CEM / MPC) toward a goal image | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |

## Open Questions
**Model-free vs model-based is a spectrum**: TD-MPC uses a model and a model-free $$V$$ beyond the horizon. Dreamer learns a model but acts with a model-free actor-critic. MuZero's "model" only predicts value-related quantities. An interesting question is whether the dynamics or the value function is cheaper to learn accurately. A model is only useful if it's easier to learn than the policy or value it replaces.

**Generality vs efficiency**: Reconstruction keeps everything, which is general but can be wasteful and unnecessary. Value-equivalence keeps only what matters for a task, which is efficient but task-specific. Self-prediction tries to sit in the middle. This opens an interesting question to how these models should be trained.

**What is in $$z$$?**: We call the latent a stand-in for state, but we don't know if it's Markov, or has any meaningful structure. Does it encode objects, positions, or physics? It is an interesting question to think about with ties to representation learning.



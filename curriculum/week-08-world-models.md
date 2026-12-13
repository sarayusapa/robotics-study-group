# Week 08 — World Models

[← Sequence Modeling](week-07-sequence-modeling.md) · **Week 8 of 11** · [Next: Generalist Policies →](week-09-generalist-policies.md)

## Outcomes

- Explain what a world model is, and how it differs from a policy and from a plain video generator.
- Decide, for a given robot problem, whether the model should predict **pixels** or **latents**, and what each choice costs.
- Contrast the main architectures through one model each: pixel diffusion (DIAMOND), a reconstruction-shaped latent (DreamerV3), a tokenizer plus diffusion transformer (Dreamer 4), a world action model (Fast-WAM), and embedding predictors (V-JEPA 2-AC, DINO-WM, LeWorldModel).
- Compare the four ways to learn visual representations without labels (reconstruct, contrast, self-distill, mask and predict), and explain why patch features beat a single global token for control.
- Argue from the evidence why dense self-supervised features have, so far, been more useful to robot *policies* (Patch Policy) than to latent *planners*.

## Why model the world?

A batsman swings at a 160 km/h pitch before the visual signal of the ball's final position has even reached the brain. They are acting on an internal model of how the ball will move; can be called a "prediction".

## Definition

Given the current state ($s\_t$) and an action $a\_t$ taken at time $t$, and a memory of the past $h\_t$, *what happens next?*

$$
p(s_{t+1} \mid s_t, a_t, h_t)
$$

## Policy vs World Model

![Policy versus world model](../assets/diagrams/week-08-policy-vs-world-model.svg)

A VLM-based policy is trained on static images and text, so it is largely blind to physical causality and temporal dynamics; it has to learn them from expensive robot data.

A world model is trained precisely on *consequences*. Once you can predict the consequences of an action sequence, you can **try $N$ plans in imagination and execute only the best one** in the real world.

### A world model as a learned simulator

| | Traditional simulator | World model |
| --- | --- | --- |
| Built from | Hand-engineered physics: rigid bodies, contact, friction, collision geometry | Real interaction data: robot trajectories, human video, internet video |
| Form | $s\_{t+1} = f(s\_t, a\_t)$ — deterministic, hand-coded | $p(s\_{t+1} \mid s\_t, a\_t)$ — learned from data |
| Strength | Fast, repeatable, exact for what it models | Models anything capturable on video; no manual engineering |
| Weakness | Only covers modelled phenomena (cloth, fluids, deformables are hard) | Only covers what was in the data; can be confidently wrong elsewhere |

## Two ways to use a world model

Whatever it predicts, a world model only helps if it changes decisions. There are two classic ways to use one (Part 2 adds a third).

**1. Plan with it (model-predictive control).** [*Visual Foresight*](https://arxiv.org/abs/1812.00568) (Ebert, Finn et al., 2018) introduced this for robots, on top of a pixel predictor that warped the current image with a predicted flow field ([Finn et al., 2016](https://arxiv.org/abs/1605.07157)):

![Planning with a world model: CEM-based MPC](../assets/diagrams/week-08-mpc-cem.svg)

1. **Sample** $N$ action sequences $a\_{t:t+H}$ from a Gaussian, where $a\_{t:t+H}$ is the actions from now ($t$) to $H$ steps ahead and $H$ is the planning horizon.
2. **Roll out** each sequence through the world model.
3. **Score** each predicted future with a cost: distance to a goal image, or a success classifier.
4. **Refit** the Gaussian to the top-$k$ sequences and repeat (the **Cross-Entropy Method**, CEM — gradient-free).
5. **Execute** only the first action(s) of the best sequence, observe the real world, and **replan**.

Replanning every step is what makes an imperfect model usable: model error can only accumulate over the short window before the next real observation. The cost is search: the number of possible action sequences grows exponentially with $H$. Visual Foresight's pixel predictions were also **blurry**, because an L2 loss averages the possible futures (the same mode-averaging problem as week 3's MSE policy). The JEPA world models in Part 4 all plan this way.

**2. Train a policy inside it (imagination RL).** Use the world model as a learned simulator, and train a policy on rollouts that never touch the real environment. Everything in Part 1 works this way.

![Latent imagination: encode once, then roll out in latent space](../assets/diagrams/week-08-latent-imagination.svg)

## Part 1. Generative world models

### DIAMOND: diffusion directly in pixel space

The blur in Visual Foresight was a property of the *loss*, not of pixels themselves. [*Diffusion for World Modeling: Visual Details Matter in Atari*](https://arxiv.org/abs/2405.12399) (Alonso et al., NeurIPS 2024) replaces L2 regression with a **diffusion model** (week 6) that samples a sharp next frame. It trains a denoiser to recover the clean next frame from a noised one:

$$
\mathcal{L}(\theta) = \mathbb{E}\Big[\big\lVert D_\theta\big(x_{t+1}^{\tau},\ \tau,\ x_{t-3:t},\ a_{t-3:t}\big) - x_{t+1} \big\rVert^2\Big]
$$

where $x\_{t+1}$ is the real next frame, $x\_{t+1}^{\tau}$ is that frame with noise of level $\tau$ added, $x\_{t-3:t}$ and $a\_{t-3:t}$ are the last 4 frames and actions it conditions on, and $D\_\theta$ is the denoiser network with weights $\theta$.

- **Architecture:** a U-Net. The past frames are stacked as extra input channels; actions and the noise level enter through adaptive group normalisation.
- **Why it is stable:** it uses the **EDM** formulation rather than DDPM. EDM predicts the clean frame when noise dominates, which keeps autoregressive rollouts stable with only **3 denoising steps** per frame.
- **The agent:** separate reward and termination heads turn the model into a full environment; an actor-critic is trained entirely inside it.
- **Result:** a mean human-normalised score of **1.46** on Atari 100k (vs 1.10 for DreamerV3 and 1.05 for IRIS).

The paper's argument for pixels: models that compress frames into a small set of discrete tokens (e.g. IRIS) make small but decisive errors — bricks flicker in Breakout, enemies turn into rewards in Asterix — and the agent learns from those errors. A DIAMOND model trained on 87 hours of *Counter-Strike* gameplay even runs as an interactive game engine at 10 Hz on one consumer GPU.

> **Takeaway.** Pixel-space prediction failed in 2016 because L2 regression averages futures. Modern generative losses (diffusion, flow matching) fix the blur. The remaining costs are compute and capacity spent on irrelevant detail.

### DreamerV3: a compact latent, shaped by reconstruction

DIAMOND generates a full frame at every imagined step. The alternative is to compress each frame into a small latent and imagine there. The first attempt, [*World Models*](https://arxiv.org/abs/1803.10122) (Ha & Schmidhuber, 2018), trained a VAE to compress frames and an RNN to predict the next latent. Its dreams **drifted**, for two reasons:

1. **Exposure bias.** The RNN is trained on *real* latents from the VAE, but in imagination it is fed its *own* sampled predictions. Small sampling errors compound across steps.
2. **Missing prior.** The VAE encodes an observation; there is no learned distribution for forming a belief when no observation is available, which is exactly the situation in imagination.

Dreamer's world model, the **Recurrent State-Space Model** (RSSM) from [PlaNet](https://arxiv.org/abs/1811.04551) (Hafner et al., 2019), fixes both by splitting the state into two paths:

![The recurrent state-space model](../assets/diagrams/week-08-rssm.svg)

$$
\begin{aligned}
\text{deterministic memory:}\quad & h_t = f(h_{t-1}, z_{t-1}, a_{t-1}) \\
\text{posterior (training, sees } o_t\text{):}\quad & z_t \sim q(z_t \mid h_t, o_t) \\
\text{prior (imagination, no } o_t\text{):}\quad & \hat{z}_t \sim p(\hat{z}_t \mid h_t) \\
\text{heads:}\quad & \hat{o}_t \sim p(o_t \mid h_t, z_t), \quad \hat{r}_t \sim p(r_t \mid h_t, z_t)
\end{aligned}
$$

where:

- $h\_t$ is the deterministic memory (a GRU hidden state), and $f$ is the recurrent update.
- $z\_t$ is the stochastic latent. $q$ is the **posterior**: the encoder's belief about $z\_t$ after seeing the real image $o\_t$.
- $p(\hat{z}\_t \mid h\_t)$ is the **prior**: the model's guess about $z\_t$ from memory alone, used when no image is available.
- The heads decode a predicted image $\hat{o}\_t$ and a predicted reward $\hat{r}\_t$, where $r\_t$ is the task reward at time $t$.

How this fixes the two problems:

- **Fix 1 — exposure bias:** $h\_t$ is deterministic — never sampled, never corrupted. Even if $z\_t$ drifts, $h\_t$ remains a clean memory anchor.
- **Fix 2 — missing prior:** the prior $p(z\_t \mid h\_t)$ is learned, and the KL term $D\_{\mathrm{KL}}(q \,\Vert\, p)$ (the KL divergence, which measures how far the prior $p$ is from the posterior $q$) forces it to match what the posterior would have inferred from the real observation. In imagination, the model samples from the prior instead.

On top of the RSSM, [Dreamer](https://arxiv.org/abs/1912.01603) (Hafner et al., 2020) trains an actor $a\_t \sim \pi\_\phi(h\_t, z\_t)$ and a critic $V\_\psi(h\_t, z\_t)$ on imagined rollouts, on $\lambda$-returns, **backpropagating through the differentiable dynamics**. Here $\pi\_\phi$ is the policy network with weights $\phi$, $V\_\psi$ is the value network with weights $\psi$ (it estimates future reward from a state), and the $\lambda$-return blends short- and long-horizon reward estimates, with $\lambda \in [0, 1]$ controlling the mix. Training alternates: collect real data, fit the RSSM (reconstruction + reward + KL), train the actor-critic in imagination.

[DreamerV3](https://arxiv.org/abs/2301.04104) (Hafner et al., 2023; *Nature* 2025) keeps all of this and contributes **robustness**: one fixed set of hyperparameters works across more than 150 tasks, from Atari to robotics to Minecraft. Each trick fixes a concrete failure:

- **Symlog predictions:** $\mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1)$ squashes targets so huge and tiny rewards train equally stably.
- **Two-hot regression:** predict rewards and values as a softmax over exponentially spaced bins, so large targets don't produce large gradients.
- **Categorical latents** (from DreamerV2) with 1% uniform mixing, so no class probability reaches zero.
- **KL balancing with free bits:** separate weights for training the prior and regularising the posterior, and stop pushing either once the KL is below 1 nat.
- **Percentile return normalisation:** scale returns by their 5th–95th percentile range, so exploration behaves the same under sparse and dense rewards.

Headline: the first agent to collect **Minecraft diamonds from scratch**, learning **online** by playing the game, with no human data. [DayDreamer](https://arxiv.org/abs/2206.14176) (Wu et al., 2022) ran the same recipe on four real robots; a quadruped learned to walk in about an hour.

Note what shapes the latent: a **pixel decoder**. $z\_t$ keeps whatever helps rebuild the frame, relevant to the task or not. Part 3 comes back to this.

### Dreamer 4: rebuilding Dreamer from diffusion and transformers

[*Training Agents Inside of Scalable World Models*](https://arxiv.org/abs/2509.24527) (Hafner, Yan & Lillicrap, 2025) is the Dreamer to study in detail. DreamerV3's world model is fast and accurate, but only in narrow environments; it cannot absorb thousands of hours of diverse video. Dreamer 4 keeps the *idea* (learn a world model, then train the agent by RL in imagination) and replaces almost every component with something you have already met in weeks 6 and 7.

| | DreamerV3 | Dreamer 4 |
| --- | --- | --- |
| Memory | RNN hidden state $h\_t$ (RSSM) | Transformer **KV cache** over a 192-frame context (week 7) |
| Latent | Stochastic categorical $z\_t$, shaped by a pixel decoder | Continuous tokens from a **causal masked-autoencoder tokenizer** (Part 3: MAE) |
| Dynamics objective | ELBO: reconstruction + KL between prior and posterior | **Shortcut forcing**: a flow-matching objective (week 6) |
| Data | Online: the agent plays and collects its own data | **Offline**: ~2.5K hours of recorded human Minecraft play, most of it usable without action labels |
| Policy | Actor-critic, return normalisation | Behaviour cloning, then imagination RL with **PMPO** |
| Headline | Diamonds from scratch, online | Diamonds **purely from offline data**: no environment interaction at all |

The pieces, in the order they are trained:

1. **Causal tokenizer.** A transformer encoder–decoder compresses each frame into a small set of continuous latent tokens. It is trained as a **masked autoencoder**: a random fraction (between 0% and 90%) of the input patches is dropped, and the decoder must rebuild the full frame (loss: MSE + 0.2 × LPIPS). It is causal in time, so frames can be encoded and decoded one at a time as the agent plays.
2. **Dynamics model.** A ~1.6B-parameter transformer predicts the next frame's tokens from past tokens and actions. Attention is factorised: space-only attention within a frame in most layers, time attention across frames every 4th layer. Each action component (mouse, keyboard) becomes its own token. The KV cache plays the role of the RSSM's $h\_t$.
3. **Shortcut forcing**, the new objective. It combines two ideas:
   - *Diffusion forcing:* every frame in the sequence gets its **own noise level** $\tau\_t$, so the model learns to denoise the next frame given a clean (or slightly noisy) past, exactly the situation of an autoregressive rollout.
   - *Shortcut models:* the network is also told the **step size** $d$ it should take, and is trained so that one big step matches two half-steps. At inference it generates each frame in just **4 denoising steps** instead of dozens.

   The network predicts the **clean latent** directly (x-prediction) rather than the velocity, which the authors found accumulates less error over long rollouts. The result runs in real time on a single GPU.
4. **Agent fine-tuning.** Task-conditioned *agent tokens* are inserted into the transformer, with small heads for the policy and reward trained by behaviour cloning. The agent tokens can read the world model's tokens, but the world model cannot read them, so the task cannot leak into the physics.
5. **Imagination RL.** The transformer is frozen; only the policy and value heads train, on rollouts imagined from dataset contexts. The policy objective, **PMPO**, uses only the *sign* of each advantage (good or bad), weights the positive and negative sets equally, and adds a KL penalty that keeps the policy close to the behaviour-cloned prior.

Results: over 90% success up to the stone pickaxe, 29% for the iron pickaxe, and **0.7% for diamonds**, a task of more than 20,000 mouse and keyboard actions, without ever touching the game, using 100× less data than OpenAI's VPT. In human-driven counterfactual tests (a person plays *inside* the model), it keeps block placement and inventory consistent where other Minecraft world models (Oasis, Lucid) drift.

**Why DreamerV3 is still worth knowing.** Dreamer 4 was trained on 256–1024 TPU-v5p chips. DreamerV3 trains on one GPU and is the version you can actually run on a robot, as DayDreamer did. Read Dreamer 4 for where world models are going, and run DreamerV3 for experiments.

### Part 1 in one table

| | DIAMOND | DreamerV3 | Dreamer 4 |
| --- | --- | --- | --- |
| Imagined state | Full frames | RSSM latent $(h\_t, z\_t)$ | Tokenizer latents + KV cache |
| Generator | Diffusion U-Net (EDM, 3 steps) | Sampled categorical latent | Transformer with shortcut forcing (4 steps) |
| What shapes the state | Pixel denoising loss | Pixel reconstruction + KL | MAE tokenizer on pixels |
| Can you watch the dream? | Yes, directly | Yes, through the decoder | Yes, through the tokenizer decoder |
| Data | Online, Atari | Online, any domain | Offline video, mostly unlabelled |
| Compute | 1 GPU | 1 GPU | Hundreds of TPUs |

All three are **generative**: somewhere in the loss, a frame is rebuilt. They also all use the world model the same way, as a simulator to train a policy in.

## Part 2. World action models: Fast-WAM

Part 1 kept the world model and the policy separate: actions go *into* the model as an input. Once the backbone is a large pretrained video model, there are other places to put the actions:

![Where actions live: AC-WM, WAM, VAM, and JEPA auxiliary](../assets/diagrams/week-08-where-actions-live.svg)

- **Action-conditioned world models (AC-WMs):** actions are an *input*. Given the current observation and planned actions, simulate the future, then plan or do RL against it. *Examples: everything in Part 1, and V-JEPA 2-AC in Part 4.*
- **World Action Models (WAMs):** a single model predicts future video **and** actions *jointly*, $p(o\_{t:t+H}, a\_{t:t+H} \mid \text{text}, o\_{\le t})$, where $o\_{t:t+H}$ and $a\_{t:t+H}$ are the next $H$ frames and actions, and $o\_{\le t}$ is every frame seen so far. The world model *is* the policy.
- **Video Action Models (VAMs):** a pretrained video backbone produces features, and a small **inverse dynamics model** (IDM) reads actions from them. *Example: mimic-video, Part 6.*

Why use a video backbone at all? VLAs inherit semantics from image–text pretraining, but must learn **dynamics and control** from expensive teleoperation data. A video model has already learned *visual dynamics* from internet video, so the robot data only needs to teach **control**.

### Fast-WAM: do WAMs need to imagine at test time?

Most WAMs *imagine, then act*: denoise a future video, then read actions from it. That is slow. [*Fast-WAM: Do World Action Models Need Test-time Future Imagination?*](https://arxiv.org/abs/2603.16666) (Yuan, Dong, Liu & Zhao, 2026; shipped in [LeRobot v0.6](https://huggingface.co/blog/lerobot-release-v060)) asks which half of that recipe actually matters: **predicting video during training**, or **generating video at test time**.

![Fast-WAM training and inference](../assets/diagrams/week-08-fast-wam.svg)

**Architecture.** A Mixture-of-Transformers with two branches that share attention:

- a **video DiT**, initialised from the Wan2.2-5B video model (its text encoder and video VAE are reused too);
- an **action expert**, a smaller DiT of the same shape (~1B parameters), producing chunks of 32 actions.

Tokens come in three groups: clean latents of the current frame, noisy latents of the future frames (training only), and noisy action tokens. The attention mask is the key design: actions and future video can both look at the current frame, but **action tokens can never attend to future video tokens**. Whatever the action expert learns about the future, it has to learn through shared weights and attention to the present, not by copying the answer.

**Training.** Both branches are trained with flow matching (week 6):

$$
\mathcal{L} = \mathcal{L}_{\text{act}} + \lambda\, \mathcal{L}_{\text{vid}}, \qquad
\mathcal{L}_{\text{act}} = \mathbb{E}\big\lVert v_\theta(y^{\tau}, \tau) - (\epsilon - y) \big\rVert^2, \quad y^{\tau} = (1 - \tau)\,y + \tau\,\epsilon
$$

where $y$ is the clean target (the action chunk for $\mathcal{L}\_{\text{act}}$; the future video latents for $\mathcal{L}\_{\text{vid}}$, which has the same form), $\epsilon$ is Gaussian noise, $\tau \in [0, 1]$ is the noise level, $y^{\tau}$ is the noised target, $v\_\theta$ is the network's predicted velocity, and $\lambda$ weights the video loss.

**Inference.** Only the current frame goes through the video branch, **once**. Its features condition the action expert, which denoises an action chunk in 10 steps. No future frame is ever generated: 190 ms per chunk on one GPU.

**The ablation that answers the question.** Same architecture, four ways of training and running it:

| Variant | Video at train time | Video at test time | LIBERO | RoboTwin 2.0 | Latency |
| --- | --- | --- | ---: | ---: | ---: |
| Fast-WAM-IDM (imagine, then act) | Yes | Generated first | 98.0% | 91.3% | 810 ms |
| Fast-WAM-Joint (denoise both together) | Yes | Generated jointly | 98.5% | 90.6% | — |
| **Fast-WAM** | Yes | **None** | 97.6% | **91.8%** | **190 ms** |
| Fast-WAM without video co-training | **No** | None | 93.5% | 83.8% | 190 ms |

Skipping imagination at test time costs almost nothing. Removing the video loss at train time costs a lot. On a real **towel-folding** task (60 hours of teleoperation on a Galaxea R1 Lite), the version without video co-training drops to about 10% success. (π0.5 was still the strongest policy on that task.)

**The lesson for this lecture.** Predicting the future was valuable as a **training signal that shapes the representation**, not as a picture to plan with. That leads straight to the next question: if what we want is the representation, *do we need to predict pixels at all?*

### WAMs vs AC-WMs

| Dimension | WAMs (Fast-WAM) | AC-WMs (Dreamer) |
| --- | --- | --- |
| Data | − instruction-labelled demos; hard to use play data or failures | + any robot data — play, failures, policy rollouts |
| Cross-embodiment | + video is embodiment-agnostic; only the action branch needs robot data | − each robot has its own action space to condition on |
| Pre-training preservation | + small gap from the pretrained video model | − action conditioning changes the input distribution |
| Beyond imitation | − behaviour-cloning paradigm; no RL or counterfactuals | + RL in imagination, planning |
| Test-time cost | + one forward pass (Fast-WAM) | − a rollout per imagined trajectory |

## Part 3. Representation learning and JEPA

Everything from here on depends on an encoder that turns an image into *useful* features without anyone having labelled those images. You have already met two ways to learn such an encoder: the VAE (week 6) and CLIP (week 7). There are four families in total, and they differ in **what the training signal is**.

![Four ways to learn a representation without labels](../assets/diagrams/week-08-ssl-objectives.svg)

The common setup: an encoder $f\_\theta$, with weights $\theta$, maps an image $x$ to an embedding $z = f\_\theta(x)$. We want $z$ to keep what matters downstream (objects, geometry, contact) and drop nuisances (lighting, sensor noise, background texture).

### 1. Reconstruct (recap of week 6)

An autoencoder compresses and rebuilds: $z = \mathrm{enc}(x)$, $\hat{x} = \mathrm{dec}(z)$, $\min \lVert \hat{x} - x \rVert^2$, where $\mathrm{dec}$ is a decoder that maps the embedding back to an image. The VAE adds a prior on $z$ ([Kingma & Welling, 2013](https://arxiv.org/abs/1312.6114)).

- **Good:** simple; cannot collapse, because the decoder needs information to rebuild the image.
- **Bad:** every pixel counts equally, so capacity goes to textures and lighting as much as to the object you are pushing. *What* gets kept is decided by the bottleneck size, not by the task.

This is how DreamerV3's latent and Dreamer 4's tokenizer are shaped.

### 2. Contrast (generalising week 7's CLIP)

CLIP pulled matching image–text pairs together and pushed mismatched pairs apart. [SimCLR](https://arxiv.org/abs/2002.05709) (Chen et al., 2020) does the same with **two augmented views of the same image** (random crop, colour jitter, blur): the two views are a positive pair, and every other image in the batch is a negative. The loss is InfoNCE ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)), the same one you saw on the CLIP slide:

$$
\mathcal{L}_i = -\log \frac{\exp\big(\mathrm{sim}(z_i, z_i^{+}) / \tau\big)}{\sum_{k} \exp\big(\mathrm{sim}(z_i, z_k) / \tau\big)}
$$

where $z\_i$ is the embedding of one view of image $i$, $z\_i^{+}$ is the embedding of the other view of the same image (the positive), $z\_k$ runs over every embedding in the batch (the positive plus all the negatives), $\mathrm{sim}$ is cosine similarity, and $\tau$ is a temperature that controls how sharply the softmax picks out the positive.

- **The augmentations define the invariances.** Whatever you randomise, the encoder learns to ignore. Randomise colour and it becomes colour-blind; that is good for recognising a mug, bad if the task is "pick the red block".
- **Negatives prevent collapse.** Mapping every image to the same vector would make positives and negatives equally similar, which the loss punishes. The cost: you need large batches of negatives.
- **Robotics:** [R3M](https://arxiv.org/abs/2203.12601) (Nair et al., 2022) uses *time* as the augmentation: frames close together in a human video are positives, frames far apart are negatives.

### 3. Self-distillation (BYOL, DINO)

Can we drop the negatives? [BYOL](https://arxiv.org/abs/2006.07733) (Grill et al., 2020) trains a **student** to predict a **teacher**'s embedding of a different view of the same image. The teacher is not trained by gradients; it is an **exponential moving average (EMA)** of the student, and its output is a stop-gradient target:

$$
\mathcal{L} = \big\lVert\, g_\theta\big(f_\theta(x^{(1)})\big) - \mathrm{sg}\big(f_{\bar{\theta}}(x^{(2)})\big) \big\rVert^2, \qquad \bar{\theta} \leftarrow \tau \bar{\theta} + (1 - \tau)\, \theta
$$

where:

- $x^{(1)}$ and $x^{(2)}$ are two augmented views of the same image.
- $f\_\theta$ is the student encoder with weights $\theta$, and $g\_\theta$ is a small predictor head on top of it.
- $f\_{\bar{\theta}}$ is the teacher: the same architecture with weights $\bar{\theta}$.
- The second equation is the EMA update: after every step, the teacher's weights move a small fraction toward the student's. $\tau$ (e.g. 0.996) sets how slowly; it is a different $\tau$ from the contrastive temperature above.

This is where **collapse** first appears. With no negatives, a constant encoder gets zero loss. What stops it in practice: the stop-gradient, the slow-moving EMA teacher, and the student's extra predictor head $g\_\theta$ break the symmetry, so the student is always chasing a target it cannot trivially match. [DINO](https://arxiv.org/abs/2104.14294) (Caron et al., 2021) adds centring and sharpening of the teacher's outputs for the same reason.

- [DINOv2](https://arxiv.org/abs/2304.07193) (Oquab et al., 2023) scales this to 142M curated images and adds a patch-level masked objective (next section). Its features segment objects without ever seeing a label, and it is the frozen encoder inside DINO-WM and Patch Policy.
- **Week 3 connection:** the representation paper from week 3's discussion, [Pari et al.](https://arxiv.org/abs/2112.01511), trains its encoder with BYOL and then imitates by nearest-neighbour lookup in that embedding space.

### 4. Mask and predict (MAE vs I-JEPA)

This is BERT for images: hide most of the input and predict what is missing.

- **[MAE](https://arxiv.org/abs/2111.06377)** (He et al., 2021): mask 75% of the patches, encode only the visible ones, and **decode the missing pixels**. The loss is in *pixel space*. In robotics, [VC-1](https://arxiv.org/abs/2303.18240) (Majumdar et al., 2023) trains an MAE on egocentric video as a general robot visual encoder, and Dreamer 4's tokenizer is a masked autoencoder too.
- **[I-JEPA](https://arxiv.org/abs/2301.08243)** (Assran et al., 2023): same masking, but a predictor outputs the **embeddings** of the masked patches, as produced by an EMA target encoder. The loss is in *embedding space*, with no decoder.

This is the central contrast of the lecture in miniature: MAE must model every pixel of the hidden region; I-JEPA only has to predict an abstract description of it, so it is free to ignore unpredictable detail. [V-JEPA](https://arxiv.org/abs/2404.08471) (Bardes et al., 2024) applies I-JEPA to video by masking space-time tubes.

### CLS token vs patch tokens

Week 7's ViT slide turned a 224×224 image into 196 patch tokens plus one CLS token. Which of these you use matters as much as how the encoder was trained:

- The **CLS token** (or the average of all patches) is one global vector. It answers *what is in the image*, which is right for classification.
- The **patch tokens** keep a spatial grid. They answer *where things are*, which is what control needs: the pusher is 2 cm left of the T-block.

Image-level objectives (CLIP, SimCLR) mainly train the global vector. Patch-level objectives (masking, DINOv2's patch loss) train the grid. Watch for this distinction in every model below.

### Summary of the four families

| Family | Training signal | What stops collapse | Gives you | Examples |
| --- | --- | --- | --- | --- |
| Reconstruct | Rebuild the pixels | The decoder needs information | Complete but unfocused latents | AE, VAE, Dreamer's decoder |
| Contrast | Pull positive pairs together, push negatives apart | The negatives | Invariances you choose via augmentation | CLIP, SimCLR, R3M |
| Self-distill | Match an EMA teacher's view | EMA + stop-gradient (+ centring) | Strong global *and* patch features | BYOL, DINO, DINOv2 |
| Mask & predict | Fill in hidden patches, as pixels or as embeddings | Pixel target (MAE) / EMA target (I-JEPA) | Dense, spatial features | MAE, VC-1, I-JEPA, V-JEPA |

For a single survey of all four, read [*A Cookbook of Self-Supervised Learning*](https://arxiv.org/abs/2304.12210) (Balestriero et al., 2023).

### Pixels or latents? Where the loss lives

Now that you know what an embedding is, look back at Parts 1 and 2. Every world model is trained by comparing a prediction against what really happened, and the single most important design decision is **in which space that comparison happens**. DIAMOND, Dreamer and Fast-WAM all compare in pixel space (directly, or through a decoder). The rest of this lecture compares in embedding space.

![Pixels versus latents](../assets/diagrams/week-08-pixels-vs-latents.svg)

- **Generative (pixel-space) world models** must be able to produce the next observation: $\mathcal{L} = d(\hat{o}\_{t+1}, o\_{t+1})$, via L2 regression, diffusion, or token likelihood. Here $o\_{t+1}$ is the real next observation (usually a camera image), $\hat{o}\_{t+1}$ is the model's prediction of it (a hat always marks a prediction), and $d$ is a distance or likelihood. Either the model works in pixels directly or it works in a latent that a decoder can turn back into pixels.
- **Predictive (latent-space) world models** only need to produce the next *embedding*: $\mathcal{L} = d\big(\hat{z}\_{t+1},\ \mathrm{sg}(\mathrm{enc}(o\_{t+1}))\big)$. Here $\mathrm{enc}$ is an encoder that compresses an image into an embedding $z$, $\hat{z}\_{t+1}$ is the predicted embedding, and $\mathrm{sg}(\cdot)$ is stop-gradient: the real embedding is treated as a fixed target, so no gradient flows into it. There is no decoder anywhere in the loss.

| | Predict pixels | Predict latents |
| --- | --- | --- |
| Supervision | Dense and free — every pixel is a label | Only as good as the encoder |
| Inspectable? | Yes — you can watch the imagined rollout | Not directly; needs probes or a separate decoder |
| Capacity spent on | *Everything*: leaves, textures, lighting, background motion | Whatever the encoder keeps — ideally objects, geometry, contact |
| Uncertainty | Blurry means under L2; needs diffusion / tokens for sharp samples | Can predict the *predictable* part and ignore noise |
| Planning cost | Expensive: generate frames for every candidate plan | Cheap: a few small vector operations per candidate |
| Main failure | Beautiful video, wrong physics | **Collapse**: the encoder maps everything to the same vector |

The self-supervised objectives above already showed this split: MAE predicts hidden *pixels*, I-JEPA predicts hidden *embeddings*. A JEPA world model makes the same move for the *next frame*.

### From I-JEPA to a JEPA world model

A **Joint-Embedding Predictive Architecture** (JEPA) is the general pattern behind I-JEPA: encode two related things, and predict the embedding of one from the embedding of the other. I-JEPA's "two things" were the visible and the hidden patches of an image. Make them the current frame and the next frame, give the predictor the action, and you have a world model with no decoder anywhere:

![JEPA world model and three ways to prevent collapse](../assets/diagrams/week-08-jepa.svg)

$$
\hat{z}_{t+1} = \mathrm{pred}(z_t, a_t), \qquad z_t = \mathrm{enc}(o_t), \qquad
\mathcal{L} = \big\lVert \hat{z}_{t+1} - \mathrm{sg}\big(\overline{\mathrm{enc}}(o_{t+1})\big) \big\rVert
$$

where $\mathrm{enc}$ is the context encoder applied to the current frame $o\_t$, $\mathrm{pred}$ is the predictor that takes the embedding $z\_t$ and action $a\_t$ and outputs the predicted next embedding $\hat{z}\_{t+1}$, and $\overline{\mathrm{enc}}$ is the target encoder (an EMA copy of $\mathrm{enc}$, or a frozen one) applied to the real next frame $o\_{t+1}$ under stop-gradient.

**Why predict in embedding space?** LeCun's argument ([*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/pdf?id=BZ5a1r-kVsf), 2022) is about uncertainty. Many futures are possible at the pixel level: exactly how the leaves move, the sensor noise. A generative model must spend capacity on all of them, or blur them. A JEPA can make its embedding *invariant* to what is unpredictable and predict only the rest, so the prediction can stay deterministic and cheap.

**The energy view.** The prediction error $E(o\_t, a\_t, o\_{t+1}) = \lVert \hat{z}\_{t+1} - z\_{t+1} \rVert$ is an **energy**: low for futures that are compatible with the present and the action, high for those that are not. Planning becomes energy minimisation: choose the actions whose predicted embedding is closest to the goal's embedding. All three models in Part 4 plan exactly this way, with CEM.

### The catch: collapse

If the encoder maps *every* frame to the same vector, the prediction error is zero. Trivially. The same strategies from self-distillation reappear here, and the models in Part 4 pick different ones:

| Strategy | How | Trade-off | Example in Part 4 |
| --- | --- | --- | --- |
| **EMA target encoder** | Targets come from a slow-moving copy of the encoder, plus stop-gradient; breaks the symmetry | Not fully end-to-end; needs tuning | V-JEPA 2 (pretraining) |
| **Frozen pretrained encoder** | Use a fixed encoder (e.g. DINOv2); collapse is impossible because the encoder never changes | No end-to-end learning; you inherit the encoder's blind spots | V-JEPA 2-AC, DINO-WM |
| **Gaussian regularisation** | Force the embedding distribution toward an isotropic Gaussian (SIGReg); provably prevents collapse | Newer; one hyperparameter | LeWorldModel |

## Part 4. JEPA world models

### V-JEPA 2-AC: a frozen video encoder plus a small action-conditioned predictor

[V-JEPA 2](https://arxiv.org/abs/2506.09985) (Assran et al., 2025) pretrains a video JEPA encoder (ViT-g) on over a million hours of internet video, with the mask-and-predict objective from Part 3. **V-JEPA 2-AC** then freezes it and adds an action-conditioned predictor:

- **Predictor:** a ~300M-parameter, 24-layer transformer with **block-causal attention**: each frame's patch features attend to their own and all earlier frames, together with the actions and end-effector states.
- **Actions:** the 7-D change in end-effector pose (position, orientation, gripper) between frames.
- **Data:** about **62 hours** of unlabelled DROID video from Franka arms. No rewards, no task labels, no success signals.
- **Loss:** L1 between predicted and actual next-frame features, with teacher forcing plus a two-step rollout loss (so the predictor also sees its own predictions as input: the exposure-bias fix again).
- **Planning:** CEM (800 samples, 10 iterations) minimising the L1 distance between the predicted embedding and a **goal image**'s embedding. Execute the first action, replan. About 16 s per action, versus about 4 minutes for the generative Cosmos world model.

Deployed zero-shot on Franka arms in two labs it had never seen (success over 10 trials, averaged across labs):

| Task | V-JEPA 2-AC | Octo (VLA baseline) |
| --- | ---: | ---: |
| Reach | 100% | 100% |
| Grasp cup / box | 65% / 25% | 15% / 0% |
| Reach with object (cup / box) | 75% / 75% | 15% / 70% |
| Pick-and-place (cup / box) | 80% / 65% | 15% / 10% |

The generative Cosmos world model, planning the same way, scored 0% on both pick-and-place tasks. Read the setup carefully, though: for pick-and-place, the model is given **two hand-picked sub-goal images** (object grasped; object near the target) in addition to the final goal. The authors list the limits themselves: sensitivity to camera placement, error accumulation and an exponentially growing search space over long horizons, and goals that must be specified as images.

[V-JEPA 2.1](https://arxiv.org/abs/2603.14482) (Mur-Labadia et al., 2026) targets V-JEPA 2's weakness: its features were good for *recognition* but spatially fragmented, poor for *dense* tasks like depth and segmentation. The fixes:

- **Dense predictive loss:** the standard JEPA loss only supervises *masked* tokens; 2.1 adds a context loss on *visible* tokens too, weighted by distance to the nearest mask so it doesn't hurt classification.
- **Deep self-supervision:** apply the loss at several intermediate encoder layers, not only the last.
- **Multi-modal tokenizer:** separate 2D (image) and 3D (video) patch embeddings with a modality token, instead of treating images as frozen videos.

Better dense features translate directly into a better world model: real-robot grasp success rises from **60% (V-JEPA 2-AC) to 80%**, and navigation planning takes ~10.6 s versus ~103 s for a generative navigation world model.

### DINO-WM: frozen image features, zero-shot planning

[DINO-WM](https://arxiv.org/abs/2411.04983) (Zhou, Pan, LeCun & Pinto, 2024) is the simplest strong latent world model and the best one to build yourself. Where V-JEPA 2-AC uses a video encoder pretrained on a million hours, DINO-WM uses an off-the-shelf **image** encoder:

- **Encoder:** frozen DINOv2, producing a **14×14 grid of patch features** (384-d each) — not the single CLS vector.
- **Predictor:** a ~19M-parameter ViT with a **frame-level causal mask**: patches of frame $t$ attend to all patches of frames $\le t$. The action is embedded by a small MLP and concatenated onto every patch.
- **Training:** teacher forcing, L2 between predicted and actual next-frame patch features. An optional decoder is trained *separately*, for visualisation only.
- **Planning:** MPC with CEM, cost $\lVert \hat{z}\_T - z\_g \rVert^2$, where $\hat{z}\_T$ is the predicted embedding at the end of the plan (step $T$) and $z\_g$ is the embedding of a goal image. No reward model, no demonstrations, no task-specific training.

Two ablations make the pixels-vs-latents case concretely:

| | Maze | Wall | Reach | Push-T |
| --- | ---: | ---: | ---: | ---: |
| DreamerV3 (pixel reconstruction) | 1.00 | 1.00 | 0.64 | 0.30 |
| DINO-WM with **CLS** token | 0.96 | 0.58 | 0.60 | 0.44 |
| DINO-WM with **patch** features | **0.98** | **0.96** | **0.92** | **0.90** |

Planning success rate, from the paper's Tables 1–2.

- **Patches beat CLS**, by a lot on contact-rich tasks: a single pooled vector throws away *where* things are.
- Letting the pixel decoder's loss flow back into the predictor *lowers* Push-T success from 0.92 to 0.80 — reconstruction pulls capacity toward details the task doesn't need.

All of DINO-WM's tasks are in simulation: navigation (maze, wall), reaching, pushing, and deformable rope and granular manipulation.

### LeWorldModel: end-to-end from pixels, no tricks

V-JEPA 2-AC and DINO-WM both avoid collapse by **freezing** an encoder someone else trained. [LeWorldModel](https://arxiv.org/abs/2603.19312) (LeWM; Maes, Le Lidec, Scieur, LeCun & Balestriero, 2026) trains the encoder and predictor **together, from raw pixels**, with no EMA, no stop-gradient and no pretrained encoder:

- **Encoder:** a ViT-Tiny (~5M parameters). The embedding is the **CLS token**, through a small projector with batch normalisation.
- **Predictor:** a ~10M-parameter transformer with a causal mask over past frames; actions enter through adaptive LayerNorm.
- **Loss:** two terms only.

$$
\mathcal{L} = \big\lVert \hat{z}_{t+1} - z_{t+1} \big\rVert^2 + \lambda\, \mathrm{SIGReg}(Z), \qquad
\mathrm{SIGReg}(Z) = \frac{1}{M} \sum_{m=1}^{M} T\big(Z u_m\big)
$$

where $z\_{t+1}$ is the encoder's embedding of the real next frame (gradients flow into it; there is no stop-gradient), $Z$ is the batch of embeddings, $u\_1, \ldots, u\_M$ are $M$ random unit directions (1024 by default), $Z u\_m$ is the batch projected onto one direction (a list of numbers), $T$ is the Epps–Pulley test statistic, which measures how far those numbers are from a standard normal distribution, and $\lambda$ (0.1 by default) is the only hyperparameter that matters.

Why this prevents collapse: a collapsed encoder puts every embedding at the same point, which is as far from a Gaussian as possible, so SIGReg punishes it. And by the Cramér–Wold theorem, if *every* 1-D projection of a distribution is Gaussian, the whole distribution is, so checking random projections is enough.

Results:

- **Cheap:** ~15M parameters, trains on one GPU in a few hours. Planning (CEM with 300 samples) finishes in under a second, up to **48× faster than DINO-WM**, because it uses one token per frame instead of a patch grid (~200× fewer tokens).
- **Competitive:** better than DINO-WM on Push-T, slightly worse on OGBench-Cube, worse on Two-Room navigation, where the low-diversity data weakens SIGReg.
- **Physically meaningful latents:** linear probes recover the agent position and the block's position and angle, and teleporting an object causes a significant spike in prediction error ("surprise"), while a colour change does not.

Note the tension with DINO-WM: LeWM gets away with a single CLS-style vector, and its decoded reconstructions lose fine details such as the end-effector's orientation. All of its tasks are simulated, short-horizon (5 planning steps), and need action-labelled data.

### Part 4 in one table

| | V-JEPA 2-AC | DINO-WM | LeWorldModel |
| --- | --- | --- | --- |
| Encoder | V-JEPA 2 ViT-g, video, frozen | DINOv2 ViT-S, image, frozen | ViT-Tiny, trained end-to-end |
| Tokens per frame | Patch grid | Patch grid (14×14) | 1 (CLS) |
| Collapse prevented by | Freezing (EMA during pretraining) | Freezing | SIGReg |
| Predictor | ~300M, block-causal | ~19M, frame-causal | ~10M, causal |
| Planning | CEM to goal image, ~16 s/action | CEM to goal image | CEM to goal image, < 1 s |
| Evaluated on | **Real** Franka: reach, grasp, pick-and-place | Sim: navigation, reach, push, rope | Sim: navigation, reach, push, cube |

> **Pixels vs latents, so far.** Latent planning is an order of magnitude cheaper than generative planning, and on the same pick-and-place tasks it beats a generative world model (Cosmos: 0%). The open question from the lecture still stands: *can latent world models match generative ones at scale?*

## Part 5. Why Patch Policy?

### Where the evidence stops

Put every JEPA world model on one chart, by the kinds of task each was shown to solve:

![Where the evidence stops: task categories evaluated by each method](../assets/diagrams/week-08-evidence-map.svg)

On a real robot, **planning with a JEPA world model stops at pick-and-place**, and even that needs hand-given sub-goal images. The frontier of robot manipulation is far past that: folding laundry, cable routing, multi-minute bimanual tasks. Those results come from **policies**: π0.5, generative WAMs such as DreamZero, or Fast-WAM's towel folding in Part 2.

Why does planning stall? Look at what fails, and it is mostly the *planner*, not the embedding:

- **Search grows exponentially with horizon.** CEM samples whole action sequences; at 7-D actions and 16 s per step, long tasks are out of reach.
- **Goals must be images.** "Fold the towel" has no single goal image, and multi-stage tasks need someone to supply the sub-goals.
- **Errors compound.** Every model in Part 4 lists long-horizon error accumulation as a limitation.

### What survived: dense self-supervised features

At the same time, one lesson kept recurring across Parts 2–4:

- DINO-WM: **patches beat CLS** (0.90 vs 0.44 on Push-T), and a pixel decoder *hurts*.
- V-JEPA 2.1: making the features **denser** raised real grasp success from 60% to 80%.
- Fast-WAM: the value of future prediction was in **shaping the representation**, not in the imagined video.

So the natural move is to keep the representation and swap the planner for a policy. That is exactly the experiment [Patch Policy](https://arxiv.org/abs/2607.18236) (Zhou, Cui, Langford, Tan, LeCun & Pinto, 2026) runs, from the same group as DINO-WM.

### Patch Policy

Most robot policies compress each image to one global token (CLS or average-pooled), while VLAs keep patches but cost billions of parameters. Patch Policy keeps the patches and stays small:

![Global token versus patch tokens with a block-causal mask](../assets/diagrams/week-08-patch-policy.svg)

- Feed the **full grid of frozen pretrained patch tokens** (DINOv2 ViT-S/14: 256 tokens per frame, 384-d) into a small transformer policy, with embeddings precomputed once.
- Use a **block-causal attention mask** — the same frame-level mask as DINO-WM and V-JEPA 2-AC: patches attend bidirectionally *within* a frame and causally *across* frames.
- Read actions with an off-the-shelf head: VQ-BeT predicts the action chunk at the last patch token of each frame; Diffusion Policy is also supported.

It is DINO-WM's architecture with the job changed: instead of predicting the next frame's patches and searching over actions, predict the action directly.

Results:

- About **40% relative improvement** over the same policies on global-pooled features; on the Cube task, the score rises from 0.28 (best global-feature policy) to 1.73. Compressing Push-T's 256 patches to 1 drops success from 0.69 to 0.48.
- Beats fine-tuned OpenVLA-OFT by about 18% with **~0.7% of its parameters** (51M vs 7.6B), at ~11 ms per forward pass with a VQ-BeT head.
- Real robot (20 trials each), against the best baseline: cable fully inserted 0.70 vs 0.60, third pen placed 0.85 vs 0.65, tool hung 0.90 vs 0.85.

**Which encoder?** Patch Policy tried five frozen encoders. DINOv2 and WebSSL were the strongest; **V-JEPA 2 ranked mid-to-low** (e.g. LIBERO Goal 0.86 vs DINOv2's 0.96), and the CLIP-style SigLIP 2 was usually last.

### How to frame it, honestly

Patch Policy is not "JEPA, scaled". Be precise about what it shows:

- It is **not a world model**. It predicts no future at all.
- Its best encoders are **image** self-supervised models (DINOv2, WebSSL), not V-JEPA.
- Its tasks are **also short-horizon** behaviour cloning: insertion, tool hanging, pen collection, Push-T, LIBERO Goal. No cloth folding either.

What it does show is the *representation* half of the JEPA story: dense, spatially grounded, self-supervised features are the right input for control, and with them a 51M policy beats a 7.6B VLA. The thesis for the discussion:

> Planning *through* a latent world model has been shown only on short, goal-image tasks. The long-horizon frontier is being won by policies. What the JEPA line has contributed so far is the **representation**, not the planner. Patch Policy is the cleanest test of that claim.

### Three ways to put world knowledge into a policy

Fast-WAM, VLA-JEPA and Patch Policy all skip test-time planning, and differ only in *how* the world knowledge reaches the policy. The first two ship in [LeRobot v0.6](https://huggingface.co/blog/lerobot-release-v060):

| Route | Model | How the world knowledge gets in | Imagination at inference? |
| --- | --- | --- | --- |
| Generative training signal | [Fast-WAM](https://arxiv.org/abs/2603.16666) | Video flow-matching loss on a shared backbone | No |
| Predictive training signal | [VLA-JEPA](https://arxiv.org/abs/2602.10098) ([LeRobot docs](https://huggingface.co/docs/lerobot/vla_jepa)) | The VLA's action tokens must predict future **V-JEPA 2 embeddings**; loss weight 0.1, dropped at inference | No |
| Frozen input features | [Patch Policy](https://arxiv.org/abs/2607.18236) | Frozen self-supervised patch tokens are the input | No |

VLA-JEPA is the JEPA counterpart of Fast-WAM: a Qwen3-VL-2B backbone produces action tokens, a flow-matching DiT head decodes action chunks, and a training-only predictor uses those action tokens to forecast future V-JEPA 2 patch embeddings. The future frames are only ever *targets*, never inputs, so the policy cannot cheat by peeking. The LeRobot port reports 96.5% average success across the four LIBERO suites.

```bash
lerobot-train \
  --policy.path=lerobot/VLA-JEPA-Pretrain \
  --policy.repo_id=your_org/your_repo \
  --dataset.repo_id=your_org/your_dataset
```

## Part 6. Architectures we haven't covered

![World model lineage, 2016 to 2026](../assets/diagrams/week-08-lineage.svg)

Most frontier world models fit one of the families above. For closed models (Genie, Odyssey, Runway, World Labs), the architecture is not published, so the family is inferred from what they take in and put out.

| Family (studied via) | Other models | What is different about them |
| --- | --- | --- |
| Generative, interactive worlds (DIAMOND, Dreamer 4) | [Genie 3](https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/) and Genie 4 (DeepMind), [Odyssey-3](https://the-decoder.com/odyssey-3-is-a-new-generative-world-model-that-you-can-try-for-free/), Runway GWM-1, [MIRA](https://arxiv.org/abs/2607.05352), Oasis (Decart), Muse (Microsoft), Matrix-Game 2.0 | Real-time, text-promptable worlds at web scale. MIRA conditions on **all four players'** actions in a *Rocket League* match, so it can attribute each change to the right agent |
| Generative, as robot simulators | NVIDIA [Cosmos](https://github.com/nvidia-cosmos), [DreamDojo](https://arxiv.org/abs/2602.06949), Ctrl-World | Open action-conditioned video models used to evaluate and train robot policies; DreamDojo pretrains on 44K hours of human video |
| Generative, as driving simulators | [Waymo World Model](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation) (built on Genie 3), Wayve GAIA, [comma.ai](https://arxiv.org/abs/2504.19077) | Simulate rare events; comma trains its shipped driving policy inside its world model |
| Internet-video pretraining | [PAN-1](https://pantograph.com/journal/pan-1), Sora 2, Veo 3 | Learn dynamics from action-free video first, add actions later. PAN-1 pretrains on 500K hours of Minecraft and post-trains with 2K hours of actions |
| WAM / VAM (Fast-WAM) | [DreamZero](https://dreamzero0.github.io/DreamZero.pdf), [LingBot-VA](https://arxiv.org/abs/2601.21998), [mimic-video](https://arxiv.org/abs/2512.15692), 1X World Model, GR00T Dreams | These *do* imagine at test time. mimic-video and 1X read actions off generated video with an inverse dynamics model; GR00T Dreams turns generated video into synthetic training data |
| JEPA (V-JEPA 2-AC, DINO-WM, LeWM) | VLA-JEPA, DUET-DINO, AMI Labs (LeCun's company; no model released yet) | Almost all JEPA world models are research releases; the deployed products above are generative |
| Structured state | [μ0](https://arxiv.org/abs/2606.13769) | Predicts **3D trajectories of interaction points** (objects, tools, hands) instead of frames or embeddings; an action expert maps traces to control |
| Explicit 3D | World Labs Marble and RTFM, Tencent HunyuanWorld | The state is explicit geometry (3D Gaussian splats, meshes): persistent and editable, but not action-conditioned dynamics in the robot sense |

Two ideas from this table deserve their own sentence:

- **Latent actions.** The original [Genie](https://arxiv.org/abs/2402.15391) (Bruce et al., 2024) learned a small discrete *action vocabulary* from unlabelled video, by asking which change between two frames a "player" could have caused. That is a fourth answer to "where do actions live": the model invents its own action space, which is how internet video without action labels becomes trainable.
- **World models as evaluators.** 1X, Ctrl-World and DreamDojo use the world model to score a policy before it reaches a real robot. That is another use, beside planning and imagination RL.

## Summary: one formula, many families

$p(s\_{t+1} \mid s\_t, a\_t, h\_t)$ — the families differ in what $s\_t$ is, where the loss is computed, and what role $a\_t$ plays.

| Family | $s\_t$ | Loss computed on | Role of $a\_t$ | How it's used | Studied via | Frontier examples |
| --- | --- | --- | --- | --- | --- | --- |
| Pixel AC-WM | Pixels | Pixels (diffusion) | Input | RL in imagination | DIAMOND | GameNGen |
| Latent AC-WM | RSSM latent $(h\_t, z\_t)$ | Pixels via decoder + KL | Input | RL in imagination | DreamerV3 | DayDreamer |
| Latent generative WM | Tokenizer latent | Latent (diffusion); tokenizer on pixels | Input | RL in imagination; interactive simulation | Dreamer 4 | Genie 3/4, Odyssey-3, Cosmos, MIRA, Waymo |
| WAM / VAM | Video latents | Video + actions | Output | A policy | Fast-WAM | DreamZero, LingBot-VA, mimic-video, 1X |
| JEPA WM | Embedding (no decoder) | Embedding | Input | Latent MPC (CEM) | V-JEPA 2-AC, DINO-WM, LeWM | V-JEPA 2.1, DUET-DINO |
| Dense-feature policy | Frozen SSL patch features | Actions only | Output | A policy | Patch Policy | VLA-JEPA (as a training loss) |
| Structured / 3D | Traces, Gaussians, meshes | Traces / geometry | Decoded by action expert | Trace → actions; 3D scenes | — | μ0, World Labs Marble |

**Open questions** (from the lecture, still open):

- **Pixels or latents?** Does pixel prediction help cross-embodiment transfer, or is it an unnecessary cost?
- **Can JEPA scale?** Latent planners are cheap and beat a generative planner on pick-and-place — can they reach long-horizon tasks, or will their value remain the representation?
- **Do we need test-time imagination?** Fast-WAM says mostly no; DreamZero and LingBot-VA still imagine. When does it pay?

## Failure modes and model-exploitation tests

A world model is useful only if it improves **real decisions**, not if it produces convincing video.

- **Compounding error:** plot prediction error against rollout horizon. Replan frequently to bound it.
- **Model exploitation:** an optimiser (CEM or an actor) will find action sequences where the model is wrong in your favour. Compare prediction error on *planner-selected* actions versus random actions; if it is much worse, the planner is exploiting the model.
- **Out-of-distribution plans:** optimise sequences longer than those seen in training and inspect the imagined states — decode them if you have a decoder, probe them if you don't.
- **Collapse (latent models):** track the variance of embeddings across a batch; a JEPA whose loss drops to zero has probably collapsed rather than learned.
- **Ignored small details (latent models):** pooled or low-resolution latents can miss the small object that decides success. Check performance with patch versus pooled features.
- **Hallucinated physics (pixel models):** sharp frames are not correct frames. Evaluate on task success, not on FVD or LPIPS alone.
- **Camera sensitivity:** V-JEPA 2-AC infers action directions from the camera view; move the camera and re-test.

## Paper discussion

Pick one pairing per session. Each sets two papers against each other along this lecture's main axis.

1. **Dense features for models *and* policies (recommended):** [DINO-WM](https://arxiv.org/abs/2411.04983) with [Patch Policy](https://arxiv.org/abs/2607.18236). Same group, same frozen patch features, same block-causal mask — one plans with them, one acts on them. *Is a good world-model representation automatically a good policy representation? Why did V-JEPA 2, a world-model encoder, rank below DINOv2 as a policy input? What would it take for a latent planner to fold a towel?*
2. **Pixels vs latents, head to head:** [DIAMOND](https://arxiv.org/abs/2405.12399) ("visual details matter") against [LeWorldModel](https://arxiv.org/abs/2603.19312) or [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) ("don't predict pixels"). *Under which tasks does each side's evidence hold? Design an experiment where they would disagree.*
3. **World models as training signal:** [Fast-WAM](https://arxiv.org/abs/2603.16666) with [VLA-JEPA](https://arxiv.org/abs/2602.10098). Both drop test-time imagination; one predicts video, the other embeddings. *If the future is never generated at inference, what exactly does the world-model loss contribute?*
4. **Scaling Dreamer:** [Dreamer 4](https://arxiv.org/abs/2509.24527), read against [DreamerV3](https://arxiv.org/abs/2301.04104). For each component that changed (RNN → transformer, ELBO → shortcut forcing, online → offline), what failure of V3 did it fix, and what did it cost? Which parts could a lab with one GPU still use?
5. **One token or a grid?** [LeWorldModel](https://arxiv.org/abs/2603.19312) (one CLS vector, 48× faster) against [DINO-WM](https://arxiv.org/abs/2411.04983) (a 14×14 patch grid). *DINO-WM says patches are essential; LeWM matches it on Push-T with one token. On which tasks would each claim break?*

## Build milestone

Build a small **DINO-WM-style latent world model** for Push-T (this is also good preparation for the pushing project):

1. Collect or download random-action Push-T trajectories. Precompute frozen DINOv2 ViT-S/14 patch features for every frame.
2. Train a small transformer predictor with a frame-level causal mask: $\hat{z}\_{t+1} = \mathrm{pred}(z\_{\le t}, a\_t)$, where $z\_{\le t}$ is the patch features of every frame up to $t$. Use an L2 loss in embedding space.
3. Plot multi-step prediction error against rollout horizon.
4. Plan with CEM toward a goal image's embedding, executing a short prefix and replanning (MPC).

Then run the ablations that answer this lecture's central question:

- **CLS vs patches:** replace the patch grid with the CLS token. How much does planning success drop?
- **Pixels vs latents:** add a pixel decoder and let its reconstruction loss flow into the predictor. Does planning improve or degrade?
- **Planner vs policy:** train a Patch-Policy-style behaviour-cloning policy on the *same* frozen features, and compare it with your CEM planner on success and time per action.
- **Replan frequency:** execute 1, 4, and 16 actions between replans.

Compare against random shooting in the true simulator as an oracle. The useful model is the one that improves real decisions, not the one with the sharpest reconstruction.

## Original lecture deck

{% include slide-deck.html week="08" count=55 title="Lecture 8: World Models" %}

---

[← Sequence Modeling](week-07-sequence-modeling.md) · [Next: Generalist Policies →](week-09-generalist-policies.md)

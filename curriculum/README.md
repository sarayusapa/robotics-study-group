# Curriculum guide

## Goal

Move from the mechanics of robot learning to the ability to design, implement, and evaluate a small modern system. The sequence is cumulative: later sessions reuse the same task contract, dataset format, and evaluation habits established in weeks 1–3.

## What is on each lecture page

- Every page of the complete source lecture deck, rendered locally
- An original concept diagram designed for this study group
- A compact method/component comparison
- Key equations with implementation interpretation
- Common failure modes and diagnostics
- A measurable build milestone
- Primary paper and project references where useful

The locally rendered decks retain the copyright and reuse terms of the source material. The additional notes and diagrams are independent study-group material.

## Tracks

- **Core:** read the guide, join the discussion, and complete the minimal build milestone.
- **Builder:** reproduce a result and submit code plus a short experiment report.
- **Presenter:** lead one paper discussion using claim → evidence → limitation → next experiment.

## Recommended common task

Use one lightweight task for several weeks so algorithm differences remain interpretable. Good choices are a simulated reaching task, planar pushing, or a small grid-world for the earliest sessions. Define:

- observation and action spaces;
- success and safety metrics;
- reset and termination rules;
- demonstration and evaluation distributions;
- compute budget and random seeds.

## Reading list by week

| Week (lecture) | Suggested discussion papers |
| ---: | --- |
| [1](week-01-introduction.md) | No required paper; agree on task and evaluation conventions. |
| [2](week-02-control-and-mdps.md) | [Simple random search provides a competitive approach to RL](https://arxiv.org/abs/1803.07055); [Deep RL Doesn't Work Yet](https://www.alexirpan.com/2018/02/14/rl-hard.html); [Curiosity-driven Exploration](https://arxiv.org/abs/1705.05363) |
| [3](week-03-imitation-learning.md) | [Causal Confusion in Imitation Learning](https://arxiv.org/abs/1905.11979); [Representation Learning for Visual Imitation](https://arxiv.org/abs/2112.01511); [Transporter Networks](https://arxiv.org/abs/2010.14406) |
| [4](week-04-reinforcement-learning-i.md) | [Evolution Strategies as a Scalable Alternative to RL](https://arxiv.org/abs/1703.03864); [Learning Synergies Between Pushing and Grasping](https://arxiv.org/abs/1803.09956); [Human-in-the-loop RL for Dexterous Manipulation](https://arxiv.org/abs/2410.21845) |
| [5](week-05-reinforcement-learning-ii.md) | [End-to-End Training of Deep Visuomotor Policies](https://arxiv.org/abs/1504.00702); [Eureka](https://arxiv.org/abs/2310.12931); [Latent Plans for Task-Agnostic Offline RL](https://arxiv.org/abs/2209.08959) |
| [6](week-06-generative-models.md) | [Diffuser](https://arxiv.org/abs/2205.09991); [Implicit Behavioral Cloning](https://arxiv.org/abs/2109.00137); [Steering Your Diffusion Policy with Latent Space RL](https://arxiv.org/abs/2506.15799) |
| [7](week-07-sequence-modeling.md) | [Decision Transformer](https://arxiv.org/abs/2106.01345); [ALOHA](https://arxiv.org/abs/2304.13705); [Humanoid Locomotion as Next Token Prediction](https://arxiv.org/abs/2402.19469) |
| [8](week-08-world-models.md) | [DINO-WM](https://arxiv.org/abs/2411.04983) + [Patch Policy](https://arxiv.org/abs/2607.18236); [DIAMOND](https://arxiv.org/abs/2405.12399) vs [V-JEPA 2.1](https://arxiv.org/abs/2603.14482); [VLA-JEPA](https://arxiv.org/abs/2602.10098) |
| [9](week-09-generalist-policies.md) | [Language Conditioned Imitation Learning](https://arxiv.org/abs/2005.07648); [Gato](https://arxiv.org/abs/2205.06175); [π*0.6](https://arxiv.org/abs/2511.14759) |
| [10](week-10-embodied-reasoning.md) | [In-Context Imitation Learning](https://arxiv.org/abs/2408.15980); [Voyager](https://arxiv.org/abs/2305.16291); [Training Strategies for Efficient Embodied Reasoning](https://arxiv.org/abs/2505.08243) |
| [11](week-11-frontiers.md) | [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf); [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html); [Intelligence without Representation](https://people.csail.mit.edu/brooks/papers/representation.pdf) |

The [official course page](https://cvg.ethz.ch/lectures/Robot-Learning/) is the source of truth for its schedule and links.

## Capstone checkpoint

By week 11, each team should have a one-page proposal containing a falsifiable question, baseline, intervention, dataset/task, primary metric, compute estimate, ablations, and a stop condition. Prefer a small clean result over an unbounded platform build.

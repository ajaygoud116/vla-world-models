# VLA World Models for Embodied Robotic Manipulation

Research project investigating whether an embodied AI system can combine visual observations, natural-language instructions, and action-conditioned predictions to perform manipulation tasks across different simulated robot embodiments.

**Status: visual-data pipeline validated; VLA implementation is the next milestone.** A state-based Behaviour Cloning (BC) baseline has been trained and completed one successful closed-loop Panda Lift episode. The raw PH demonstrations have now been replayed to generate 84x84 agentview RGB observations for all 200 demonstrations, and image/action counts have been verified. A vision-language-action policy, learned World Action Model, predictive planner, and multi-embodiment model are not yet implemented.

## Research question

Can an embodied AI system use visual observations, language instructions, and predicted action consequences to perform manipulation tasks across different simulated robot embodiments?

## Current scope

- Simulator: MuJoCo / robosuite
- Initial embodiment: Franka Panda
- Initial task: Lift
- robomimic Lift PH dataset: 200 demonstrations, 9,666 transitions
- Official split: 180 training demonstrations / 20 validation demonstrations
- Visual data: replay-rendered agentview RGB, 84x84, uint8
- Visual dataset integrity: 200/200 demos; 9,666 actions and 9,666 next-observation images; zero count-alignment failures
- Initial policy: state-based MLP Behaviour Cloning model
- Compute: prototype experiments on Google Colab

The low-dimensional dataset contains robot and object state observations and actions, but no camera frames or human-authored language instructions. The raw PH demonstration file also has camera observations disabled in its original metadata. We replayed its recorded simulator states to render agentview images into a separate derived HDF5 file. This is a replay-derived visual dataset, not camera footage originally recorded in the source file.

The initial language condition will be the fixed task-level instruction "Lift the cube." This is not human-authored language diversity. The current BC baseline is **not a VLA model**.

## Research milestones

1. **State-based BC baseline** — completed initial offline training and one successful closed-loop episode; repeated seeded evaluation remains pending.
2. **Visual-language data pipeline** — completed state replay, agentview rendering for all 200 demonstrations, and image/action count-integrity check.
3. **Vision-language action policy** — next: use image and task text inputs with a project-defined 7D Panda action decoder.
4. **World Action Model** — planned: predict future latent states conditioned on candidate actions.
5. **Predictive planning** — planned: select actions using predicted consequences and compare against direct policy execution.
6. **Second embodiment and ablations** — planned: evaluate embodiment conditioning and action adapters across robots with different action dimensions.

## Current baseline results

### Offline action prediction

The initial notebook experiment trained an MLP on 8,640 training transitions and evaluated on 1,026 validation transitions:

| Metric | Result |
|---|---:|
| Best validation epoch | 13 |
| Normalized validation MSE | 0.1713 |
| Action MAE (original units) | 0.0676 |
| Action RMSE (original units) | 0.1853 |
| Gripper action MAE | 0.2092 |

Validation loss began increasing after the early best epoch, indicating overfitting. Gripper prediction error was higher than the other action dimensions, and raw predictions sometimes exceeded the nominal action interval before clipping.

### First closed-loop evaluation

The trained BC policy was loaded into the compatible Panda Lift simulation and executed for one episode:

| Metric | Result |
|---|---:|
| Episode steps | 51 |
| Environment success | True |
| Total normalized reward | 1.0 |
| Initial cube height | 0.8303 m |
| Final cube height | 0.84145 m |
| Table height | 0.8000 m |
| Vertical displacement | +0.0112 m |
| Fraction of action values clipped | 1.4% |

The simulator defines Lift success as cube body height greater than table height plus 0.04 m. The final cube height exceeded this threshold (0.8400 m) by approximately 1.45 mm.

This is **one successful rollout**, not a reliable success-rate estimate. Repeated seeded evaluation is still required. The offline action metrics and closed-loop task result are separate measurements.

## Repository layout

```text
configs/       Experiment configurations
data/          Dataset instructions and metadata (no raw datasets committed)
notebooks/     Exploratory Colab notebooks
src/           Reusable training, data, model, and evaluation code
reports/       Methodology, experiment records, limitations
tests/         Unit and integrity tests
```

## Setup

The initial experiments were run in Google Colab with a compatible robosuite / MuJoCo environment. The current replay environment used robosuite 1.5.2 and MuJoCo 3.9.0. The raw dataset metadata records robosuite 1.5.0; the low-dimensional dataset metadata records 1.5.1. Full visual replay completed under 1.5.2, but exact version-matched replay fidelity has not yet been established. Exact dependency versions and reproducible installation instructions will be pinned after validation.

See [data/README.md](data/README.md), [reports/methodology.md](reports/methodology.md), and [reports/experiment_log.md](reports/experiment_log.md).

## Data access and licensing

The robomimic Lift PH datasets are maintained by the robomimic project. This repository does not redistribute source HDF5 datasets or replay-derived image datasets. Obtain the source data using the official [robomimic project](https://github.com/ARISE-Initiative/robomimic) dataset instructions and review applicable terms and attribution requirements before use.

## Research acknowledgement

This work builds on prior research and open-source infrastructure; it does not claim to reproduce those systems in full.

- robomimic: robot learning framework and demonstration dataset.
- MuJoCo and robosuite: physics simulation and manipulation environments.
- OpenVLA: reference for vision-language-action model design.
- V-JEPA 2: reference for predictive visual representations and action-conditioned prediction.
- DreamerV3: reference for learned world models and model-based planning.

See [REFERENCES.md](REFERENCES.md) for bibliographic details. Third-party methods, datasets, pretrained weights, and code remain subject to their respective licenses. Any future use of pretrained encoders will be explicitly acknowledged.

## Limitations

- Simulation-only; no physical robot deployment.
- Current learned policy covers one simulated robot and one task.
- Current BC inputs include privileged object-state information.
- VLA policy, learned world model, and predictive planner are not yet implemented.
- The visual observations are replay-rendered from simulator states under robosuite 1.5.2, while the source raw dataset metadata records 1.5.0; replay fidelity across versions remains a caveat.
- The initial language label is a single fixed task-level instruction, not human-authored language diversity.
- Only one successful closed-loop BC episode has been recorded; no success-rate claim is made.
- No claim of outperforming open-source baselines is made.

## Citation

This repository is an evolving research project. A formal citation will be added once the project has a stable research release.

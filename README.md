# VLA World Models for Embodied Robotic Manipulation

Research project investigating whether an embodied AI system can combine visual observations, natural-language instructions, and action-conditioned predictions to perform manipulation tasks across different simulated robot embodiments.

**Status: early research prototype.** A state-based Behaviour Cloning (BC) baseline has been trained and has completed one successful closed-loop Panda Lift episode. A vision-language-action policy, learned World Action Model, predictive planner, and multi-embodiment model are still planned work, not completed capabilities.

## Research question

Can an embodied AI system use visual observations, language instructions, and predicted action consequences to perform manipulation tasks across different simulated robot embodiments?

## Current scope

- Simulator: MuJoCo / robosuite
- Initial embodiment: Franka Panda
- Initial task: Lift
- robomimic Lift PH low-dimensional dataset: 200 demonstrations, 9,666 transitions
- Official split: 180 training demonstrations / 20 validation demonstrations
- Initial policy: state-based MLP Behaviour Cloning model
- Additional raw PH demonstration file inspected for simulator-state replay and future image extraction
- Compute: prototype experiments on Google Colab

The low-dimensional dataset contains robot and object state observations and actions, but no camera frames or human-authored language instructions. The inspected raw demonstration file contains actions and simulator states; its metadata also has camera observations disabled. It is not itself an image dataset. Therefore, the current BC baseline is **not a VLA model**.

## Research milestones

1. **State-based BC baseline** — inspect the dataset, train a state-to-action policy, and evaluate it in simulation.
2. **Visual-language data pipeline** — replay simulator states to render camera observations, verify image/action alignment, and associate a documented task instruction with each demonstration.
3. **Vision-language action policy** — add image observations and task-language conditioning; train a project-defined action decoder.
4. **World Action Model** — predict future latent states conditioned on candidate actions.
5. **Predictive planning** — select actions using predicted consequences and compare against direct policy execution.
6. **Second embodiment and ablations** — evaluate embodiment conditioning and action adapters across robots with different action dimensions; run controlled experiments.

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

The initial experiments were run in Google Colab with a compatible robosuite / MuJoCo environment. The current evaluation environment used robosuite 1.5.2 and MuJoCo 3.9.0. Dataset metadata records different robosuite versions for the low-dimensional and raw files; replay compatibility must be checked rather than assumed. Exact dependency versions and reproducible installation instructions will be pinned after validation.

See [data/README.md](data/README.md), [reports/methodology.md](reports/methodology.md), and [reports/experiment_log.md](reports/experiment_log.md).

## Data access and licensing

The robomimic Lift PH datasets are maintained by the robomimic project. This repository does not redistribute HDF5 datasets. Obtain them using the official [robomimic project](https://github.com/ARISE-Initiative/robomimic) dataset instructions and review applicable terms and attribution requirements before use.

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
- Current baseline is not vision-based, language-conditioned, or predictive.
- Only one successful closed-loop BC episode has been recorded; no success-rate claim is made.
- No claim of outperforming open-source baselines is made.

## Citation

This repository is an evolving research project. A formal citation will be added once the project has a stable research release.

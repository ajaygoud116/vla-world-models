# VLA World Models for Embodied Robotic Manipulation

Research project investigating whether an embodied AI system can combine visual observations, natural-language instructions, and action-conditioned predictions to perform manipulation tasks across different simulated robot embodiments.

**Status: early research prototype.** The repository currently documents the research plan and the first state-based Behaviour Cloning (BC) baseline. A vision-language-action policy, learned World Action Model, predictive planner, and multi-embodiment model are planned work, not completed capabilities.

## Research question

Can an embodied AI system use visual observations, language instructions, and predicted action consequences to perform manipulation tasks across different robot embodiments?

## Current scope

- Simulator: MuJoCo / robosuite
- Initial embodiment: Franka Panda
- Initial task: Lift
- Demonstration data: robomimic Lift PH, 200 demonstrations and 9,666 transitions
- Split supplied by the dataset: 180 training demonstrations / 20 validation demonstrations
- Initial policy: state-based MLP Behaviour Cloning model
- Compute: prototype experiments on Google Colab

The current robomimic file is the **low-dimensional** dataset. It contains robot and object state observations and actions, but does not contain camera images or human-authored language instructions. Therefore, the current BC baseline is **not a VLA model**.

## Research milestones

1. **Data and BC baseline** — inspect the dataset, reproduce preprocessing, train a state-to-action policy, and evaluate it in simulation.
2. **Visual-language action policy** — add image observations and task-language conditioning; train an action decoder on demonstrations.
3. **World Action Model** — predict future latent states conditioned on candidate actions.
4. **Predictive planning** — select actions using predicted consequences and compare against direct policy execution.
5. **Second embodiment** — evaluate embodiment conditioning and action adapters across robots with different action dimensions.
6. **Ablations and reporting** — compare components with controlled experiments, fixed splits, seeds, and documented limitations.

## Current baseline result

An initial notebook experiment trained an MLP on 8,640 training transitions and evaluated on 1,026 validation transitions:

| Metric | Initial result |
|---|---:|
| Best validation epoch | 13 |
| Normalized validation MSE | 0.1713 |
| Action MAE (original units) | 0.0676 |
| Action RMSE (original units) | 0.1853 |
| Gripper action MAE | 0.2092 |

These are **offline action-prediction metrics**, not simulated task success. Validation loss began increasing after the early best epoch, indicating overfitting. The predicted gripper output also exceeded the environment's action bounds before clipping. These issues require investigation.

The notebook experiment is exploratory; the repository training pipeline is being made reproducible. Do not interpret these numbers as a benchmark result or claim successful learned manipulation until closed-loop simulation evaluation is complete.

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

The initial experiments were run in Google Colab with a compatible robosuite / MuJoCo environment. Exact dependency versions and reproducible installation instructions will be pinned after compatibility validation. See [data/README.md](data/README.md) and [reports/methodology.md](reports/methodology.md).

## Data access and licensing

The robomimic Lift PH dataset is maintained by the robomimic project. This repository does not redistribute the HDF5 dataset. Obtain it using the official [robomimic project](https://github.com/ARISE-Initiative/robomimic) dataset instructions and review its terms and attribution requirements before use.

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
- Current data and baseline cover one simulated robot and one task.
- Current BC inputs include privileged object-state information.
- Current baseline is not vision-based, language-conditioned, or predictive.
- No claim of outperforming open-source baselines is made.

## Citation

This repository is an evolving research project. A formal citation will be added once the project has a stable research release.

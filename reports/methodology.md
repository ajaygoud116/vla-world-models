# Research Methodology

## Research question

Can an embodied AI system use visual observations, language instructions, and predicted action consequences to perform manipulation tasks across different simulated robot embodiments?

## Stage 1 — State-based imitation-learning baseline

Train a Behaviour Cloning policy to map robot and object state to the demonstrated 7-dimensional Panda action. Use the official robomimic train/validation demonstration masks.

This is a diagnostic baseline. Because it uses object-state observations, it is not a camera-grounded policy.

### Current evidence

- Offline BC evaluation has been completed on the official demonstration-level split.
- One learned-policy closed-loop Panda Lift episode has succeeded under the simulator's 4 cm lift threshold.
- This single rollout is a proof of execution, not a reliability estimate. Repeated seeded evaluation remains necessary.

## Stage 2 — Visual-language-action data pipeline

The low-dimensional HDF5 file does not provide RGB frames or language labels. The inspected raw PH file contains recorded simulator states and actions, with camera observations disabled in its metadata.

The planned pipeline is:

1. Read the raw file's recorded environment arguments and simulator states.
2. Recreate a compatible robosuite environment.
3. Replay each recorded state and render the configured camera view.
4. Validate rendered frames against recorded robot/object states.
5. Preserve the observation/action timestep alignment.
6. Associate a fixed task-level instruction (initially "Lift the cube.") with each demonstration.
7. Store dataset provenance, camera configuration, software versions, and split membership.

The inspected raw metadata configures agentview at 84x84. It does not establish a wrist-camera stream. A wrist/eye-in-hand view can be added only after the camera is explicitly configured and validated.

The fixed instruction is a weak task label, not human-authored language diversity. This initial experiment will test visual conditioning plus a task text token, not broad language generalization.

The raw file records robosuite 1.5.0, the low-dimensional file records 1.5.1, and the current Colab environment uses 1.5.2. Replay compatibility must be established before trusting rendered training frames.

## Stage 3 — Vision-language-action policy

Use a documented pretrained visual or vision-language encoder where feasible, and train a project-defined action decoder for the Panda's 7-dimensional action space.

Record:
- Encoder architecture and checkpoint identifier.
- Model and dataset licenses.
- Image preprocessing and camera viewpoint.
- Tokenizer and exact instruction format.
- Frozen, partially fine-tuned, or PEFT/LoRA strategy.
- Training/validation split and random seeds.
- Offline action metrics and closed-loop task success separately.

The initial dataset contains only one task and one fixed instruction. Do not interpret results as general language understanding.

## Stage 4 — Action-conditioned world model

Learn a predictive representation model conditioned on current observations and candidate actions. Evaluate multi-step prediction, not merely one-step reconstruction. Compare against an action-independent predictor.

The model must predict consequences that vary with the candidate action; a generic next-frame predictor is not sufficient evidence of an action-conditioned world model.

## Stage 5 — Predictive planning

Generate candidate action sequences, score predicted outcomes, execute a short horizon, observe again, and replan. Compare direct policy execution with policy-plus-planning under the same evaluation conditions.

## Stage 6 — Cross-embodiment evaluation

Add a second simulated robot with a different action dimension. Document action semantics, coordinate frames, normalization, embodiment conditioning, and adapter design. Compare separate policies against a shared conditioned model.

## Evaluation principles

- Preserve demonstration-level train/validation separation.
- Fix and report random seeds.
- Report offline action-prediction metrics separately from closed-loop task success.
- Evaluate across multiple environment reset seeds.
- Report per-embodiment performance and failure cases.
- Track configuration, dependency versions, checkpoints, and experiment logs.
- Do not claim superiority without comparable baselines and repeated evaluation.

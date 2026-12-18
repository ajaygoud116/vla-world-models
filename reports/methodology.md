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

The low-dimensional HDF5 file does not provide RGB frames or language labels. The raw PH file contains recorded simulator states and actions, with camera observations disabled in its original metadata.

### Completed pipeline

1. Read the raw file's recorded environment arguments and simulator states.
2. Recreate the robosuite environment for data processing.
3. Replay all 200 recorded demonstrations and render the agentview camera at 84x84.
4. Verify the generated image tensor shape and dtype on a sample trajectory.
5. Check all 200 demonstrations: 9,666 actions, 9,666 next-observation images, zero count mismatches.
6. Record the rendering environment, camera configuration, and output artifact provenance.

The generated HDF5 artifact is stored in the Colab workspace as `ph_agentview_84.hdf5`; it is not committed to this repository. The image arrays are stored under `data/<demo>/next_obs/agentview_image`.

### Temporal convention and remaining validation

The replay output stores rendered images under `next_obs`. Count equality is not sufficient to establish the correct observation/action pairing. The VLA loader must explicitly construct the current observation for action (a_t), inspect whether it is sourced from the original `obs` or shifted `next_obs`, and verify the transition indexing before training. Do not silently train by pairing (a_t) with (o_{t+1}).

The raw file metadata records robosuite 1.5.0; the replay environment used robosuite 1.5.2 and MuJoCo 3.9.0. The full replay completed, but exact version-matched replay fidelity has not been established.

The inspected metadata configures agentview only. No wrist/eye-in-hand view is included.

### Language annotation

The demonstrations describe one task: lifting the cube. The initial fixed instruction "Lift the cube." can be associated with each trajectory as a task-level conditioning label. It is a weak task label, not human-authored language diversity. This initial experiment will test visual conditioning plus a task text representation, not broad language generalization.

## Stage 3 — Vision-language-action policy (next)

Build a policy that consumes an agentview RGB image and the task instruction, and predicts the Panda's 7-dimensional OSC_POSE action.

Initial design:
- Use a documented pretrained vision-language encoder with image and text pathways.
- Begin with frozen encoders to fit the available Colab T4 compute budget.
- Implement a project-defined trainable action decoder and any required feature-fusion layers.
- Keep privileged object-state vectors out of the core VLA input.
- Treat proprioception as an explicit, separately evaluated ablation rather than silently including object state.
- Preserve the official 180-demo train / 20-demo validation split.
- Record the exact checkpoint, processor/tokenizer, preprocessing, action normalization, seed, and software versions.
- Evaluate offline action prediction and multi-seed closed-loop task success separately.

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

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

## Stage 2 — Visual data replay and transition construction

The low-dimensional HDF5 file does not provide RGB frames or language labels. The raw PH file contains recorded simulator states and actions, with camera observations disabled in its original metadata.

### Completed pipeline

1. Read the raw file's recorded environment arguments and simulator states.
2. Recreate the robosuite environment for data processing.
3. Replay all 200 recorded demonstrations and render the agentview camera at 84x84.
4. Verify the generated image tensor shape and dtype on a sample trajectory.
5. Check all 200 demonstrations: 9,666 actions and 9,666 next-observation images, zero count mismatches.
6. Inspect the replay HDF5 structure and confirm that both `obs/agentview_image` and `next_obs/agentview_image` exist.
7. Verify the official masks: 180 training demos (8,640 transitions), 20 validation demos (1,026 transitions), and zero overlap.

The generated HDF5 artifact is stored in the Colab workspace as `ph_agentview_84.hdf5`; it is not committed to this repository.

### Temporal convention

For behaviour cloning, construct samples as:

`(obs[t].agentview_image, instruction) -> actions[t]`

For transition-based world-model learning, retain:

`(obs[t].agentview_image, actions[t], next_obs[t].agentview_image)`

Do not pair the action at index `t` with the post-action image at index `t` as though it were the pre-action input. The current and next observation groups have been confirmed in the inspected replay output. Their equal per-demo counts are a structural check, not proof of exact physical replay fidelity.

The raw file metadata records robosuite 1.5.0; the replay environment used robosuite 1.5.2 and MuJoCo 3.9.0. The full replay completed, but exact version-matched replay fidelity has not been established.

The inspected metadata configures agentview only. No wrist/eye-in-hand view is included.

### Language annotation

The demonstrations describe one task: lifting the cube. The initial fixed instruction "Lift the cube." can be associated with each trajectory as a task-level conditioning label. It is a weak task label, not human-authored language diversity. This initial experiment will test visual conditioning plus a task text representation, not broad language generalization.

## Stage 3 — Vision-language-action policy (offline prototype trained; closed-loop validation pending)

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

The frozen `openai/clip-vit-base-patch32` image and text encoders have been run successfully to create normalized 512D features for 8,640 training and 1,026 validation transitions. A project-defined 1024D-to-7D action decoder has been trained and checkpointed. Best epoch was 57; validation action MAE was 0.10906 and RMSE was 0.22273. The highest per-dimension errors were in z translation (MAE 0.18394) and gripper (MAE 0.31271). These are offline metrics. The CLIP VLA closed-loop simulator rollout has not yet been completed; do not conflate it with the separate state-based BC rollout success.

The initial dataset contains only one task and one fixed instruction. Do not interpret results as general language understanding.

## Stage 4 — Action-conditioned world model (not yet started)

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

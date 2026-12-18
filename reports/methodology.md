# Research Methodology

## Research question

Can an embodied AI system use visual observations, language instructions, and predicted action consequences to perform manipulation tasks across different simulated robot embodiments?

## Staged methodology

### Stage 1 — State-based imitation-learning baseline

Train a Behaviour Cloning policy to map robot and object state to the demonstrated 7-dimensional Panda action. Use the official robomimic train/validation demonstration masks.

This is a diagnostic baseline. Because it uses object-state observations, it is not a camera-grounded policy.

### Stage 2 — Vision-language-action policy

Introduce rendered camera observations and a task instruction. Use a documented pretrained vision-language encoder where feasible, and train a project-defined action decoder. Record the encoder checkpoint, license, preprocessing, tokenizer/prompt format, and fine-tuning strategy.

The current low-dimensional dataset does not supply image frames or language labels. Image extraction or a suitable image-containing dataset must be obtained and validated before this stage.

### Stage 3 — Action-conditioned world model

Learn a predictive representation model conditioned on current observations and candidate actions. Evaluate multi-step prediction, not merely one-step reconstruction. Compare against an action-independent predictor.

### Stage 4 — Predictive planning

Generate candidate action sequences, score predicted outcomes, execute a short horizon, observe again, and replan. Compare direct policy execution with policy-plus-planning.

### Stage 5 — Cross-embodiment evaluation

Add a second simulated robot with a different action dimension. Document action semantics, coordinate frames, normalization, embodiment conditioning, and adapter design. Compare separate policies against a shared conditioned model.

## Evaluation principles

- Preserve demonstration-level train/validation separation.
- Fix and report random seeds.
- Report offline action metrics separately from closed-loop task success.
- Evaluate across multiple environment reset seeds.
- Report per-embodiment performance and failure cases.
- Track configuration, dependency versions, checkpoints, and experiment logs.
- Do not claim superiority without comparable baselines and repeated evaluation.

## Current baseline observation

The first notebook BC run used 8,640 training transitions and 1,026 validation transitions. Best validation epoch was 13; action MAE was approximately 0.0676 and RMSE approximately 0.1853. Gripper MAE was approximately 0.2092. Validation loss increased after the early best epoch, suggesting overfitting. Predicted gripper values exceeded the nominal action range, so deployment-time clipping and its effect must be evaluated explicitly.

These results are preliminary and have not established closed-loop task success.

# Current Limitations and Claims Policy

## Validated so far

1. A state-based Behaviour Cloning policy has been trained on robomimic Lift PH demonstrations.
2. The 33-dimensional feature mapping and world-frame controller configuration were checked against the live Panda Lift environment.
3. One closed-loop rollout completed the simulator's Lift success condition.

## Current limitations

1. The implemented learned baseline is state-based Behaviour Cloning, not a VLA model.
2. The low-dimensional dataset contains no camera images or human-authored language instructions.
3. The raw PH file inspected so far contains simulator states and actions; camera observations are disabled in its metadata. Camera rendering from replay has not yet been performed.
4. The state input includes object state, which is privileged information relative to a camera-only policy.
5. Only one simulated embodiment (Panda) and one task (Lift) have been studied.
6. Only one successful closed-loop episode has been recorded. Reliability and success rate are unknown.
7. The initial BC run showed overfitting and relatively high gripper prediction error.
8. The raw dataset metadata records robosuite 1.5.0, the low-dimensional dataset records 1.5.1, and the current evaluation environment uses 1.5.2. Replay compatibility across these versions requires verification.
9. The dataset metadata establishes an agentview camera configuration but no wrist-camera observation stream. A second camera must not be claimed until configured and validated.
10. The task instruction associated with the demonstrations will initially be a fixed task-level label, not a set of human-authored diverse instructions.

## Claims policy

Do not claim:
- A completed VLA system before image and language conditioning are implemented and evaluated.
- A completed World Action Model before action-conditioned future prediction is implemented and evaluated.
- Cross-embodiment generalization before testing a second robot.
- A reliable manipulation success rate based on one successful episode.
- Real-world deployment or physical robot performance.
- Outperformance of open-source baselines without controlled comparative evidence.
- Wrist-camera or multi-view training data before those streams are actually generated and validated.

Update this document as limitations are resolved, retaining an experiment history.

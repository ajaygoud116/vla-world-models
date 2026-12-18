# Current Limitations and Claims Policy

## Current limitations

1. The implemented learned baseline is state-based Behaviour Cloning, not a VLA model.
2. The current low-dimensional dataset contains no camera images or human-authored language instructions.
3. The state input includes object state, which is privileged information for a vision-only robot.
4. Only one simulated embodiment (Panda) and one task (Lift) have been studied.
5. The scripted grasp controller is not a learned policy.
6. Offline action prediction metrics do not establish closed-loop manipulation success.
7. The initial BC run showed overfitting and relatively high gripper prediction error.
8. The learned policy has not yet been validated in closed-loop simulation.

## Claims policy

Do not claim:
- A completed VLA system before image and language conditioning are implemented and evaluated.
- A completed World Action Model before action-conditioned future prediction is implemented and evaluated.
- Cross-embodiment generalization before testing a second robot.
- Real-world deployment or physical robot performance.
- Outperformance of open-source baselines without controlled comparative evidence.

Update this document as limitations are resolved, retaining an experiment history.

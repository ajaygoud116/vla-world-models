# Experiment Log

## BC-Panda-Lift-001 — Initial notebook baseline

**Status:** Preliminary offline evaluation; not yet reproduced from the repository training entry point.

- Dataset: robomimic Lift PH low-dimensional
- Demonstrations: 200
- Train/validation demonstrations: 180 / 20
- Train/validation transitions: 8,640 / 1,026
- Input: 33-dimensional concatenated robot/object state
- Output: 7-dimensional Panda action
- Model: MLP, hidden dimensions 256 and 256, ReLU
- Optimizer: AdamW
- Learning rate: 1e-3
- Weight decay: 1e-5
- Batch size: 256
- Epochs: 60
- Seed: 42
- Best epoch: 13
- Best normalized validation MSE: 0.171255
- Action MAE: 0.067562
- Action RMSE: 0.185287
- Gripper MAE: 0.209197

### Observations

Training loss continued to decline while validation loss deteriorated after the early best epoch. This is consistent with overfitting. Gripper prediction error was substantially higher than the other action dimensions. Predicted gripper outputs ranged outside the nominal action interval [-1, 1].

### Interpretation and next steps

These results measure offline action prediction only. They do not establish closed-loop task success. Investigate gripper label distribution and temporal context, then evaluate the learned policy in simulation using a documented action-clipping policy and multiple reset seeds.

Do not compare this result with other published systems without matching datasets, splits, action definitions, and evaluation protocols.

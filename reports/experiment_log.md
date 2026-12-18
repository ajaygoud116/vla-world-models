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

### Interpretation

These results measure offline action prediction. They do not by themselves establish closed-loop task success.

## BC-Panda-Lift-002 — First closed-loop learned-policy rollout

**Status:** One successful episode; preliminary, not a success-rate evaluation.

- Policy: checkpoint from BC-Panda-Lift-001
- Environment: robosuite Lift, Panda
- Dataset action reference frame: world
- Evaluation controller reference frame: world
- Observation input: 33-dimensional state vector
- Feature mapping: end-effector position (3), end-effector quaternion (4), gripper position (2), joint position (7), joint velocity (7), object state (10)
- Episode length: 51 steps
- Total normalized reward: 1.0
- Environment success: true
- Initial cube height: 0.8303 m
- Final cube height: 0.841452 m
- Table height: 0.8000 m
- Cube vertical displacement: +0.0112 m
- Raw predicted action range: [-1.0748, 0.9675]
- Executed action range after clipping: [-1.0, 0.9675]
- Fraction of action values clipped: 0.014
- Mean absolute gripper command: 0.8895

### Success-condition verification

The installed Lift environment implements success as:

`cube_height > table_height + 0.04`

For this episode, the threshold was 0.8400 m. The final cube height was approximately 0.84145 m, clearing the threshold by approximately 1.45 mm. Therefore, the environment success flag represents a genuine Lift success under the task's implemented criterion.

The cube's displacement from its initial height (+1.12 cm) is not the same quantity as its final clearance above the table (+4.15 cm). This explains why the displacement appears small despite the success flag.

### Interpretation and limitations

This is the first observed closed-loop success by the learned BC policy. It demonstrates that the model can complete at least one simulated episode under this setup. It does not establish repeatability, robustness, or generalization.

Next evaluation:
- Run multiple independent reset seeds.
- Report success rate and episode-level variation.
- Record failure cases and cube-height trajectories.
- Keep the action clipping rule fixed and report clipping frequency.
- Verify compatibility across the dataset's recorded robosuite versions and the evaluation environment.

## DATA-PH-RAW-001 — Raw demonstration file inspection

**Status:** Initial raw-file audit completed; subsequently superseded by the replay experiment below.

- File: `demo_v15.hdf5`
- Dataset: robomimic Lift PH
- Demonstrations: 200
- Total transitions recorded in file metadata: 9,666
- First inspected demonstration: `demo_0`
- First demo sample count: 59
- First demo actions shape: (59, 7)
- First demo simulator states shape: (59, 32)
- Stored demonstration groups: actions, controller_info, interventions, policy_acting, states, user_acting, user_info
- Dataset metadata: `use_camera_obs=false`
- Dataset metadata environment version: robosuite 1.5.0
- Controller: OSC_POSE, delta control, world reference frame
- Robot: Panda
- Task: Lift

The raw file contains simulator states and actions, not pre-rendered camera images. Its metadata specifies an agentview camera configuration (84x84) but camera observations are disabled. The raw file metadata reports robosuite 1.5.0, while the low-dimensional file metadata reports 1.5.1. The current evaluation environment is robosuite 1.5.2. These version differences remain a replay-compatibility caveat.

No wrist-camera stream has been established in this dataset. Do not claim paired agentview and wrist-camera observations until a valid wrist camera source is configured and verified.

## DATA-PH-REPLAY-001 — Full agentview rendering and observation-pair validation

**Status:** Completed; all 200 demonstrations replayed and the HDF5 observation groups inspected.

- Source: robomimic Lift PH raw demonstration file `demo_v15.hdf5`
- Source demonstrations: 200
- Source transitions: 9,666
- Output: `ph_agentview_84.hdf5` (local Colab artifact; not committed)
- Rendering environment: robosuite 1.5.2, MuJoCo 3.9.0
- Camera: agentview
- Image resolution: 84x84 RGB
- Stored image dtype: uint8
- Current observation images: `data/<demo>/obs/agentview_image`
- Next observation images: `data/<demo>/next_obs/agentview_image`
- Replay result: 200/200 trajectories written successfully
- Verified demonstrations: 200
- Total actions: 9,666
- Official training split: 180 demonstrations / 8,640 transitions
- Official validation split: 20 demonstrations / 1,026 transitions
- Split overlap: zero
- Both image groups were observed in the inspected demo with shape (59, 84, 84, 3), dtype uint8
- Earlier full-dataset integrity pass: 9,666 actions and 9,666 next-observation images; zero count mismatches

### Temporal convention

The replay HDF5 contains both `obs` and `next_obs` image groups. The intended policy sample is the current image `obs[t]` paired with demonstrated action `actions[t]`. The corresponding `next_obs[t]` is reserved as the post-action observation for transition-based world-model training. The VLA loader must preserve this indexing and must not silently pair `actions[t]` with `next_obs[t]`.

The group shapes and counts establish structural alignment, but they do not independently prove exact physical replay fidelity. The source metadata records robosuite 1.5.0, while rendering used 1.5.2 and MuJoCo 3.9.0. Exact version-matched replay fidelity has not been established.

### Interpretation and caveats

The visual observations were generated by replaying recorded simulator states; they were not RGB frames stored in the original source dataset. The current dataset contains one configured view (agentview), one task, and one robot. The instruction label remains the fixed task-level string "Lift the cube.".

## VLA-PANDA-LIFT-001 — Frozen CLIP feature extraction and action decoder

**Status:** Offline training completed; closed-loop simulator rollout pending.

- Image encoder: `openai/clip-vit-base-patch32`, frozen
- Text instruction: "Lift the cube."
- Image feature: normalized 512D CLIP visual embedding from current `obs/agentview_image`
- Text feature: normalized 512D CLIP text embedding
- Policy input: concatenated 1024D image + instruction embedding
- Target: 7D Panda OSC_POSE action
- Split: official 180-demo train / 20-demo validation
- Train transitions: 8,640
- Validation transitions: 1,026
- Feature cache: `embodied_intelligence/features/panda_lift_clip_features.npz` (Google Drive; not committed)
- Decoder: 1024 -> 512 GELU/dropout(0.15) -> 256 GELU/dropout(0.10) -> 7
- Optimizer: AdamW, learning rate 3e-4, weight decay 1e-4
- Batch size: 256
- Maximum epochs: 60
- Best epoch: 57
- Best normalized validation loss: 0.465654
- Validation action MAE: 0.109057
- Validation action RMSE: 0.222725
- Per-dimension MAE (x, y, z, rot-x, rot-y, rot-z, gripper): 0.11081, 0.08389, 0.18394, 0.01536, 0.02215, 0.03454, 0.31271
- Checkpoint: `embodied_intelligence/checkpoints/panda_lift_vla_clip_decoder.pt` (Google Drive; not committed)

### Interpretation and limitations

This is a small frozen-CLIP + project-defined action-decoder VLA prototype, not a reproduction of OpenVLA. The dataset contains one task and one fixed instruction, so language generalization has not been tested. The strongest prediction errors are in the z and gripper dimensions. Predictions are clipped to the simulator action range at execution; the effect of clipping must be reported.

These are offline action-prediction metrics only. No successful closed-loop rollout of this CLIP VLA checkpoint has yet been recorded. The earlier successful closed-loop result belongs to the separate privileged-state BC baseline, not this VLA.

### Next experiments

1. Restore the Colab runtime dependencies if the runtime has reset, then run the CLIP VLA checkpoint in Panda Lift.
2. Record cube-height trajectory, success flag, action clipping, gripper commands, and failure mode.
3. If the rollout is interpretable, run multiple reset seeds and report success rate.
4. Extract aligned CLIP features for both `obs[t]` and `next_obs[t]`, then begin the action-conditioned latent World Action Model. Compare it against an action-independent next-latent predictor.

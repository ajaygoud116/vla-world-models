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

**Status:** File downloaded and structure inspected; image extraction not yet performed.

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

The raw file contains simulator states and actions, not pre-rendered camera images. Its metadata specifies an agentview camera configuration (84x84) but camera observations are disabled. The intended next step is to replay simulator states with the official robomimic state-to-observation conversion workflow and verify the resulting frames against action indices.

The raw file metadata reports robosuite 1.5.0, while the low-dimensional file metadata reports robosuite 1.5.1. The current evaluation environment is robosuite 1.5.2. These version differences must be treated as a replay-compatibility risk and checked experimentally.

No wrist-camera stream has been established in this dataset. Do not claim paired agentview and wrist-camera observations until a valid wrist camera source is configured and verified.

## DATA-PH-REPLAY-001 — Full agentview rendering and count-integrity validation

**Status:** Completed; all 200 demonstrations replayed and image/action counts verified.

- Source: robomimic Lift PH raw demonstration file `demo_v15.hdf5`
- Source demonstrations: 200
- Source transitions: 9,666
- Output: `ph_agentview_84.hdf5` (local Colab artifact; not committed)
- Rendering environment: robosuite 1.5.2, MuJoCo 3.9.0
- Camera: agentview
- Image resolution: 84x84 RGB
- Stored image dtype: uint8
- Rendered image location: `data/<demo>/next_obs/agentview_image`
- Replay result: 200/200 trajectories written successfully
- Verified demonstrations: 200
- Total actions: 9,666
- Total next-observation images: 9,666
- Count-alignment failures: 0
- Sample frame shape: (84, 84, 3)
- Sample frame dtype: uint8

A one-demonstration replay was inspected first; its image tensor had shape (59, 84, 84, 3), dtype uint8, and non-constant pixel values. The full replay then completed, and the integrity pass confirmed that every demonstration has the same number of recorded actions and rendered next-observation images.

### Interpretation and caveats

The visual observations were generated by replaying recorded simulator states; they were not RGB frames stored in the original source dataset. Count equality is a necessary integrity check, but does not alone prove physical replay fidelity or establish that each frame is paired with the intended pre-action observation. The training loader must explicitly construct and verify current-observation/action/next-observation transitions and document the one-step temporal convention.

The source metadata records robosuite 1.5.0, while rendering used 1.5.2. The replay completed, but exact version-matched replay fidelity has not been established. The current dataset contains one configured view (agentview), one task, and one robot. The instruction label remains the fixed task-level string "Lift the cube.".

### Next experiment

Implement a visual-language-conditioned Panda action policy using agentview images and the fixed task instruction. Preserve the official demonstration-level train/validation split. Begin with a frozen, documented pretrained image/text encoder and a project-defined trainable 7D action decoder. Keep privileged object state out of the core VLA input; evaluate any proprioception use as a separately reported ablation.

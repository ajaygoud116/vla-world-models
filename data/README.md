# Dataset

## robomimic Lift PH (low-dimensional)

The initial baseline uses the robomimic Lift PH low-dimensional HDF5 dataset.

Observed metadata from the downloaded file:

- Task: Lift
- Environment version recorded in metadata: robosuite 1.5.1
- Robot: Panda
- Demonstrations: 200
- Transitions: 9,666
- Supplied split: 180 training demonstrations, 20 validation demonstrations
- Action dimension: 7
- Camera observations: disabled
- Object observations: enabled

The first inspected demonstration contains state observations, actions, next observations, rewards, dones, and simulator states. Observation fields include end-effector pose, gripper state, joint state, and a 10-dimensional object state.

## Important limitations

- This low-dimensional file does not contain RGB camera frames.
- It does not contain human-authored natural-language instructions.
- Object state is privileged information relative to a camera-only policy.
- Dataset controller metadata must be respected when replaying actions. In particular, the metadata records world-frame input and robosuite 1.5.1. Do not assume action semantics are identical across controller configurations or simulator versions.

## Download

Follow the official instructions at https://github.com/ARISE-Initiative/robomimic. Do not commit the raw HDF5 file to this repository unless its license and redistribution terms explicitly permit it.

For the initial Colab setup, the file was stored at:

`/content/robomimic/datasets/lift/ph/low_dim_v15.hdf5`

## Split integrity

Use the dataset-provided `mask/train` and `mask/valid` demonstration lists. Do not randomly split individual transitions: that can leak temporally adjacent transitions from the same demonstration across train and validation.

"""Load demonstration-level train/validation splits from robomimic HDF5."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


DEFAULT_OBSERVATION_KEYS = (
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "robot0_joint_pos",
    "robot0_joint_vel",
    "object",
)


def _decode_names(dataset: h5py.Dataset) -> list[str]:
    return [
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in dataset[:]
    ]


@dataclass
class TransitionSplit:
    observations: np.ndarray
    actions: np.ndarray
    demonstration_names: list[str]


def load_split(
    hdf5_path: str | Path,
    mask_name: str,
    observation_keys: tuple[str, ...] = DEFAULT_OBSERVATION_KEYS,
) -> TransitionSplit:
    """Load transitions from the demonstrations named by an HDF5 mask.

    The split is performed at demonstration level using the masks supplied
    with robomimic. Adjacent transitions from one demonstration are never
    randomly divided between train and validation.
    """
    hdf5_path = Path(hdf5_path)
    if not hdf5_path.is_file():
        raise FileNotFoundError(hdf5_path)

    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []

    with h5py.File(hdf5_path, "r") as handle:
        if "data" not in handle or "mask" not in handle:
            raise KeyError("Expected HDF5 groups 'data' and 'mask'.")

        if mask_name not in handle["mask"]:
            raise KeyError(f"Mask '{mask_name}' not found.")

        demo_names = _decode_names(handle["mask"][mask_name])

        if not demo_names:
            raise ValueError(f"Mask '{mask_name}' contains no demonstrations.")

        for demo_name in demo_names:
            if demo_name not in handle["data"]:
                raise KeyError(f"Demonstration '{demo_name}' is missing.")

            demo = handle["data"][demo_name]
            obs_group = demo["obs"]

            missing = [key for key in observation_keys if key not in obs_group]
            if missing:
                raise KeyError(f"{demo_name} is missing observations: {missing}")

            state = np.concatenate(
                [obs_group[key][:].astype(np.float32) for key in observation_keys],
                axis=1,
            )
            action = demo["actions"][:].astype(np.float32)

            if state.shape[0] != action.shape[0]:
                raise ValueError(
                    f"Transition mismatch in {demo_name}: "
                    f"{state.shape[0]} observations, {action.shape[0]} actions."
                )

            observations.append(state)
            actions.append(action)

    x = np.concatenate(observations, axis=0)
    y = np.concatenate(actions, axis=0)

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Dataset contains NaN or infinite values.")

    return TransitionSplit(x, y, demo_names)

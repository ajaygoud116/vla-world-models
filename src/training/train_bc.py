"""Train the state-based Panda Lift Behaviour Cloning baseline.

Example:
    python -m src.training.train_bc --config configs/bc_panda_lift.yaml
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.robomimic_dataset import load_split
from src.models.bc_policy import BehaviourCloningPolicy


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = int(config["experiment"]["seed"])
    set_seed(seed)

    requested_device = config["experiment"].get("device", "auto")
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device == "auto"
        else torch.device(requested_device)
    )

    data_cfg = config["data"]
    keys = tuple(data_cfg["observation_keys"])
    train = load_split(data_cfg["path"], data_cfg["train_mask"], keys)
    valid = load_split(data_cfg["path"], data_cfg["valid_mask"], keys)

    if set(train.demonstration_names) & set(valid.demonstration_names):
        raise RuntimeError("Train and validation demonstration masks overlap.")

    # Fit normalization statistics on training transitions only.
    x_mean = train.observations.mean(axis=0)
    x_std = np.maximum(train.observations.std(axis=0), 1e-6)
    y_mean = train.actions.mean(axis=0)
    y_std = np.maximum(train.actions.std(axis=0), 1e-6)

    x_train = (train.observations - x_mean) / x_std
    x_valid = (valid.observations - x_mean) / x_std
    y_train = (train.actions - y_mean) / y_std
    y_valid = (valid.actions - y_mean) / y_std

    train_ds = TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train)
    )
    valid_ds = TensorDataset(
        torch.from_numpy(x_valid), torch.from_numpy(y_valid)
    )

    batch_size = int(config["training"]["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False)

    model_cfg = config["model"]
    model = BehaviourCloningPolicy(
        input_dim=x_train.shape[1],
        action_dim=y_train.shape[1],
        hidden_dims=tuple(model_cfg["hidden_dims"]),
    ).to(device)

    training_cfg = config["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    loss_fn = nn.MSELoss()

    best_valid_loss = float("inf")
    best_epoch = 0
    epochs = int(training_cfg["epochs"])

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []

        for states, actions in train_loader:
            states, actions = states.to(device), actions.to(device)
            predicted = model(states)
            loss = loss_fn(predicted, actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        valid_losses = []
        with torch.no_grad():
            for states, actions in valid_loader:
                states, actions = states.to(device), actions.to(device)
                valid_losses.append(loss_fn(model(states), actions).item())

        train_loss = float(np.mean(train_losses))
        valid_loss = float(np.mean(valid_losses))

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "input_dim": x_train.shape[1],
                "action_dim": y_train.shape[1],
                "hidden_dims": list(model_cfg["hidden_dims"]),
                "observation_keys": list(keys),
                "x_mean": x_mean,
                "x_std": x_std,
                "y_mean": y_mean,
                "y_std": y_std,
                "seed": seed,
                "epoch": epoch,
                "validation_loss": valid_loss,
                "train_demonstrations": train.demonstration_names,
                "valid_demonstrations": valid.demonstration_names,
            }

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"train={train_loss:.6f} | valid={valid_loss:.6f}"
            )

    # Evaluate the best checkpoint, not the final epoch.
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        predicted_norm = model(
            torch.from_numpy(x_valid).to(device)
        ).cpu().numpy()

    predicted_actions = predicted_norm * y_std + y_mean
    mae = np.mean(np.abs(predicted_actions - valid.actions), axis=0)
    rmse = np.sqrt(np.mean((predicted_actions - valid.actions) ** 2, axis=0))

    print(f"Best epoch: {best_epoch}")
    print(f"Best normalized validation MSE: {best_valid_loss:.6f}")
    print(f"Overall action MAE: {np.mean(np.abs(predicted_actions - valid.actions)):.6f}")
    print(f"Overall action RMSE: {np.sqrt(np.mean((predicted_actions - valid.actions) ** 2)):.6f}")
    print("Per-dimension MAE:", np.round(mae, 6))
    print("Per-dimension RMSE:", np.round(rmse, 6))

    checkpoint_cfg = config["checkpoint"]
    output_dir = Path(checkpoint_cfg["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / checkpoint_cfg["filename"]
    torch.save(checkpoint, output_path)
    print(f"Saved checkpoint: {output_path}")


if __name__ == "__main__":
    main()

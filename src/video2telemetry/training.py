"""Minimal model training primitives; labels must be validated before use."""

import json
from pathlib import Path

import torch
import torch.nn.functional as functional


def weighted_huber(predictions, targets, weights=None):
    if predictions.ndim != 2 or predictions.shape != targets.shape or predictions.shape[1] != 7:
        raise ValueError("Expected matching batch x 7 predictions and targets")
    losses = functional.huber_loss(predictions, targets, reduction="none").mean(dim=0)
    if weights is None:
        weights = torch.ones_like(losses)
    if weights.shape != losses.shape or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Expected seven finite nonnegative weights")
    return (losses * weights).mean(), losses


def save_checkpoint(path, model, optimizer, *, epoch, config, normalization, split, seed, training_state=None):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "config": config, "normalization": normalization, "split": split, "seed": seed,
                "training_state": training_state}, path)


def load_checkpoint(path, model, optimizer, *, device="cpu"):
    # Checkpoints are trusted local artifacts; never open untrusted pickle files.
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state


def run_epoch(model, batches, mean, scale, *, device="cpu", optimizer=None,
              weights=None, max_grad_norm=1.0):
    """Run one normalized training or validation epoch over (flow, label) batches.

    Callers must compute mean and scale from training routes only. Each flow
    window is independent; the model starts its GRU hidden state afresh.
    """
    device = torch.device(device)
    mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
    scale = torch.as_tensor(scale, dtype=torch.float32, device=device)
    if mean.shape != (7,) or scale.shape != (7,) or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid training normalization")
    if max_grad_norm <= 0:
        raise ValueError("Gradient clipping threshold must be positive")
    channel_weights = None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=device)
    # Move the model before creating its optimizer; moving here could leave the
    # optimizer attached to parameters on a different device.
    model_device = next(model.parameters()).device
    if model_device.type != device.type or (device.index is not None and model_device.index != device.index):
        raise ValueError("Move the model to the requested device before creating the optimizer")
    model.train(optimizer is not None)
    count = 0
    total = torch.zeros(7, dtype=torch.float64, device=device)
    with torch.set_grad_enabled(optimizer is not None):
        for flow, targets in batches:
            flow = torch.as_tensor(flow, dtype=torch.float32, device=device)
            targets = torch.as_tensor(targets, dtype=torch.float32, device=device)
            if targets.ndim != 2 or targets.shape[1] != 7 or len(targets) != len(flow) or not torch.isfinite(targets).all() or not torch.isfinite(flow).all():
                raise ValueError("Training batches must contain finite flow and seven-channel targets")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            predictions = model(flow)
            loss, channels = weighted_huber(predictions, (targets - mean) / scale, channel_weights)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
            total += channels.detach().double() * len(targets)
            count += len(targets)
    if not count:
        raise ValueError("Cannot run an epoch without samples")
    per_channel = (total / count).cpu()
    w = torch.ones(7, dtype=torch.float64) if channel_weights is None else channel_weights.detach().cpu().double()
    return {"loss": float((per_channel * w).mean()), "per_channel": per_channel.tolist(), "samples": count}


def fit_model(model, train_batches, validation_batches, *, mean, scale, split,
              output_dir, config, seed=0, epochs=10, learning_rate=0.001,
              patience=3, device="cpu", smoke_test=False, resume=False):
    """Train a small model with validation-selected checkpoints.

    The caller must enforce that loaders match the supplied split, calculate
    `mean` and `scale` using training routes only, and seed before constructing
    the model. This function checks route lists but cannot inspect loader data.
    A deliberate single-route debugging run requires `smoke_test=True`; its
    validation loss is not evidence of generalization.
    """
    train_routes = set(split.get("train", []))
    validation_routes = set(split.get("validation", []))
    test_routes = set(split.get("test", []))
    if not train_routes or not validation_routes:
        raise ValueError("Training and validation route lists are required")
    if (train_routes & test_routes) or (validation_routes & test_routes):
        raise ValueError("Test routes must remain isolated")
    if train_routes & validation_routes and not smoke_test:
        raise ValueError("Training and validation routes overlap")
    if epochs < 1 or patience < 1 or learning_rate <= 0:
        raise ValueError("Invalid training configuration")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_path, latest_path, history_path = output / "best.pt", output / "latest.pt", output / "history.json"
    if not resume and (best_path.exists() or latest_path.exists() or history_path.exists()):
        raise FileExistsError("Refusing to overwrite an existing training run")
    torch.manual_seed(seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    normalization = {"mean": list(map(float, mean)), "scale": list(map(float, scale))}
    settings = dict(config, smoke_test=smoke_test, epochs=epochs, learning_rate=learning_rate,
                    patience=patience, device=str(device))
    history, best, stale = [], float("inf"), 0
    start_epoch = 1
    if resume:
        if not (latest_path.is_file() and best_path.is_file() and history_path.is_file()):
            raise FileNotFoundError("Resume requires latest and best checkpoints and history")
        state = torch.load(latest_path, map_location=device, weights_only=True)
        old_settings = {k: v for k, v in state["config"].items() if k != "epochs"}
        new_settings = {k: v for k, v in settings.items() if k != "epochs"}
        if "model_id" not in old_settings and new_settings.get("model_id") == "flow_gru":
            old_settings["model_id"] = "flow_gru"
        if old_settings != new_settings or state["normalization"] != normalization or state["split"] != split or state["seed"] != seed:
            raise ValueError("Resume configuration, normalization, split or seed differs")
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if not history or history[-1]["epoch"] != state["epoch"] or state["training_state"] is None:
            raise ValueError("History and latest checkpoint are inconsistent")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        saved = state["training_state"]
        best, stale = saved["best"], saved["stale"]
        torch.set_rng_state(saved["cpu_rng"].cpu())
        if torch.device(device).type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        start_epoch = state["epoch"] + 1
        if start_epoch > epochs:
            raise ValueError("Requested epoch count has already been completed")
    for epoch in range(start_epoch, epochs + 1):
        train = run_epoch(model, train_batches, mean, scale, device=device, optimizer=optimizer)
        val = run_epoch(model, validation_batches, mean, scale, device=device)
        history.append({"epoch": epoch, "train": train, "validation": val})
        improved = val["loss"] < best
        if improved:
            best, stale = val["loss"], 0
        else:
            stale += 1
        training_state = {"best": best, "stale": stale, "cpu_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else []}
        save_checkpoint(latest_path, model, optimizer, epoch=epoch, config=settings,
                        normalization=normalization, split=split, seed=seed, training_state=training_state)
        if improved:
            save_checkpoint(best_path, model, optimizer, epoch=epoch, config=settings,
                            normalization=normalization, split=split, seed=seed, training_state=training_state)
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if stale >= patience:
            break
    return history

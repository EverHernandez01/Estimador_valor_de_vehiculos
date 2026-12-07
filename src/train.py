#!/usr/bin/env python3
"""Phase 3: train the embedding MLP on log1p(precio_millones).

The target transform makes the training loss penalise relative error, which
aligns optimisation with MAPE. Model selection and early stopping use
validation MAPE on back-transformed predictions.

Run from the project root:
    python src/train.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import CATEGORICAL_FEATURES, RANDOM_STATE, TARGET_TRANSFORM  # noqa: E402
from src.model import FasecoldaMLP, count_parameters  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

REPORT_PATH = OUTPUTS_DIR / "03_training_report.txt"
LOG_PATH = OUTPUTS_DIR / "03_training_log.txt"
HISTORY_PATH = MODELS_DIR / "training_history.json"
MODEL_PATH = MODELS_DIR / "best_model.pt"
MODEL_CONFIG_PATH = MODELS_DIR / "best_model_config.json"
LOSS_CURVE_PATH = FIGURES_DIR / "loss_curve.png"
VAL_RMSE_PATH = FIGURES_DIR / "val_rmse_all.png"

LINE_WIDTH = 98
BASE_HIDDEN_DIMS = (256, 128, 64)
DROPOUT = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
HUBER_DELTA = 0.5  # log1p space: ~65% relative error before the linear region
# (name, loss, batch_size, hidden_dims, residual). MSE + batch 64 won the earlier
# loss/batch search, so this grid varies depth and width only. Uniform widths
# allow residual blocks, which keep deep stacks trainable.
EXPERIMENTS: list[tuple[str, str, int, tuple[int, ...], bool]] = [
    ("mse_bs64", "mse", 64, BASE_HIDDEN_DIMS, False),
    ("plain_5x256", "mse", 64, (256,) * 5, False),
    ("plain_4x512", "mse", 64, (512,) * 4, False),
    ("res_6x256", "mse", 64, (256,) * 6, True),
    ("res_8x256", "mse", 64, (256,) * 8, True),
    ("res_6x512", "mse", 64, (512,) * 6, True),
]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_tensors(
    frame: pd.DataFrame, cat_columns: list[str], num_columns: list[str]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a processed split into categorical, numeric and target tensors."""
    cat_tensor = torch.tensor(
        frame[cat_columns].to_numpy(dtype=np.int64), dtype=torch.long
    )
    num_tensor = torch.tensor(
        frame[num_columns].to_numpy(dtype=np.float32), dtype=torch.float32
    )
    target_values = torch.tensor(
        frame["precio_millones"].to_numpy(dtype=np.float32), dtype=torch.float32
    )
    if TARGET_TRANSFORM == "log1p":
        target_tensor = torch.log1p(target_values)
    elif TARGET_TRANSFORM == "identity":
        target_tensor = target_values
    else:
        raise ValueError(f"Unsupported target transform: {TARGET_TRANSFORM}")
    return cat_tensor, num_tensor, target_tensor


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a model and return loss/MAE/RMSE/MAPE plus raw predictions.

    The criterion is computed in the training-target space. MAE/RMSE/MAPE are
    computed in COP after back-transforming predictions with expm1; no
    positivity floor is applied here, so the selection cannot game the floor.
    """
    model.eval()
    loss_sum = 0.0
    rows = 0
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for cat_inputs, num_inputs, target in loader:
        cat_inputs = cat_inputs.to(device)
        num_inputs = num_inputs.to(device)
        target = target.to(device)
        prediction = model(cat_inputs, num_inputs)
        loss = criterion(prediction, target)
        loss_sum += float(loss.item()) * len(target)
        rows += len(target)
        predictions.append(prediction.cpu())
        targets.append(target.cpu())
    prediction_tensor = torch.cat(predictions)
    target_tensor = torch.cat(targets)
    if TARGET_TRANSFORM == "log1p":
        prediction_cop = torch.expm1(prediction_tensor) * 1_000_000
        target_cop = torch.expm1(target_tensor) * 1_000_000
    elif TARGET_TRANSFORM == "identity":
        prediction_cop = prediction_tensor * 1_000_000
        target_cop = target_tensor * 1_000_000
    else:
        raise ValueError(f"Unsupported target transform: {TARGET_TRANSFORM}")
    errors = prediction_cop - target_cop
    rmse = float(torch.sqrt(torch.mean(errors**2)))
    mae = float(torch.mean(torch.abs(errors)))
    mape = float(torch.mean(torch.abs(errors / target_cop)) * 100)
    return {
        "loss": loss_sum / rows,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "pred": prediction_tensor,
        "target": target_tensor,
    }


def train_experiment(
    name: str,
    loss_name: str,
    batch_size: int,
    hidden_dims: tuple[int, ...],
    residual: bool,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    cat_columns: list[str],
    num_columns: list[str],
    cat_cardinalities: dict[str, int],
    embedding_dims: dict[str, int],
    device: torch.device,
    max_epochs: int,
    patience: int,
    seed: int,
    log_lines: list[str],
) -> dict[str, Any]:
    """Train one configuration with early stopping on validation RMSE."""
    set_seed(seed)
    output_bias = float(train_dataset.tensors[2].mean().item())
    model = FasecoldaMLP(
        cat_columns=cat_columns,
        num_columns=num_columns,
        cat_cardinalities=cat_cardinalities,
        embedding_dims=embedding_dims,
        hidden_dims=hidden_dims,
        dropout=DROPOUT,
        output_bias=output_bias,
        residual=residual,
    ).to(device)

    if loss_name == "mse":
        criterion: nn.Module = nn.MSELoss()
    elif loss_name == "huber":
        criterion = nn.HuberLoss(delta=HUBER_DELTA)
    else:
        raise ValueError(f"Unknown loss: {loss_name}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-5
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=512, shuffle=False, num_workers=0
    )

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_rmse": [],
        "val_mae": [],
        "val_mape": [],
        "lr": [],
    }
    best_state: dict[str, torch.Tensor] | None = None
    best_val_mape = float("inf")
    best_val_metrics: dict[str, float] | None = None
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.perf_counter()

    print(
        f"\n>>> {name}: loss={loss_name}, batch={batch_size}, hidden={list(hidden_dims)}, "
        f"residual={residual}, params={count_parameters(model):,}"
    )
    log_lines.append(
        f"START {name} | loss={loss_name} | batch={batch_size} | "
        f"hidden={list(hidden_dims)} | residual={residual} | "
        f"target={TARGET_TRANSFORM} | params={count_parameters(model):,} | "
        f"output_bias={output_bias:.4f}"
    )

    epochs_run = 0
    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        model.train()
        train_loss_sum = 0.0
        rows = 0
        for cat_inputs, num_inputs, target in train_loader:
            cat_inputs = cat_inputs.to(device)
            num_inputs = num_inputs.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(cat_inputs, num_inputs)
            loss = criterion(prediction, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {name} at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(target)
            rows += len(target)
        train_loss = train_loss_sum / rows

        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["mape"])
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_rmse"].append(val_metrics["rmse"])
        history["val_mae"].append(val_metrics["mae"])
        history["val_mape"].append(val_metrics["mape"])
        history["lr"].append(current_lr)

        improved = val_metrics["mape"] < best_val_mape - 1e-4
        if improved:
            best_val_mape = val_metrics["mape"]
            best_epoch = epoch
            best_val_metrics = {
                "loss": val_metrics["loss"],
                "rmse": val_metrics["rmse"],
                "mae": val_metrics["mae"],
                "mape": val_metrics["mape"],
            }
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        line = (
            f"epoch={epoch:03d} | train_loss={train_loss:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} | val_rmse={val_metrics['rmse']:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} | val_mape={val_metrics['mape']:.2f}% | "
            f"lr={current_lr:.2e}"
        )
        log_lines.append(f"{name} | {line}")
        if epoch == 1 or epoch % 10 == 0 or improved:
            print(f"{name} | {line}" + (" *" if improved else ""))

        if epochs_no_improve >= patience:
            message = f"{name} | early stopping at epoch {epoch} (best epoch {best_epoch})"
            print(message)
            log_lines.append(message)
            break

    if best_state is None or best_val_metrics is None:
        raise RuntimeError(f"No best checkpoint for {name}")
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - start_time

    result: dict[str, Any] = {
        "name": name,
        "loss": loss_name,
        "batch_size": batch_size,
        "hidden_dims": list(hidden_dims),
        "residual": residual,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "best_val_rmse": best_val_metrics["rmse"],
        "best_val_mae": best_val_metrics["mae"],
        "best_val_mape": best_val_metrics["mape"],
        "best_val_loss": best_val_metrics["loss"],
        "train_time_seconds": elapsed,
        "parameter_count": count_parameters(model),
        "output_bias": output_bias,
        "history": history,
        "model": model,
    }
    log_lines.append(
        f"END {name} | best_epoch={best_epoch} | best_val_mape={best_val_metrics['mape']:.2f}% | "
        f"best_val_rmse={best_val_metrics['rmse'] / 1_000_000:.4f}M | "
        f"best_val_mae={best_val_metrics['mae'] / 1_000_000:.4f}M | time={elapsed:.1f}s"
    )
    print(
        f"    best epoch {best_epoch} | val MAPE {best_val_metrics['mape']:.2f}% | "
        f"val RMSE {best_val_metrics['rmse'] / 1_000_000:.2f}M COP | time {elapsed:.1f}s"
    )
    return result


def plot_best_curve(best: dict[str, Any], path: Path) -> None:
    """Plot the best run's train/val loss and validation errors."""
    history = best["history"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["epoch"], history["train_loss"], label="train loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="val loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel(f"{best['loss'].upper()} loss")
    axes[0].set_title("Loss curves")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        history["epoch"],
        [value / 1_000_000 for value in history["val_rmse"]],
        label="val RMSE",
    )
    axes[1].plot(
        history["epoch"],
        [value / 1_000_000 for value in history["val_mae"]],
        label="val MAE",
    )
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("millones de COP")
    axes[1].set_title("Validation errors")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    figure.suptitle(
        f"Best run: {best['name']} | best epoch {best['best_epoch']} | "
        f"val RMSE {best['best_val_rmse'] / 1_000_000:.2f}M COP"
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_comparison(results: list[dict[str, Any]], path: Path) -> None:
    """Plot validation RMSE curves for every successful experiment."""
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for result in results:
        history = result["history"]
        axis.plot(
            history["epoch"],
            [value / 1_000_000 for value in history["val_rmse"]],
            label=f"{result['name']} (best {result['best_val_rmse'] / 1_000_000:.2f}M)",
        )
    axis.set_xlabel("epoch")
    axis.set_ylabel("val RMSE (millones de COP)")
    axis.set_title("Experiment comparison")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def format_hidden(hidden_dims: list[int]) -> str:
    """Compact layer description: '6x512' for uniform stacks, '256-128-64' otherwise."""
    if len(set(hidden_dims)) == 1:
        return f"{len(hidden_dims)}x{hidden_dims[0]}"
    return "-".join(str(width) for width in hidden_dims)


def fmt_cop(value_cop: float) -> str:
    """Format a COP amount."""
    return f"{value_cop:,.0f}"


def main() -> None:
    """Run all Phase 3 experiments, save the best model and write the report."""
    parser = argparse.ArgumentParser(description="Train the Fasecolda embedding MLP.")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    for directory in (MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    processed_files = [
        DATA_DIR / f"{split}.parquet" for split in ("train", "val", "test")
    ] + [DATA_DIR / "preprocessing_metadata.json"]
    if not all(path.exists() for path in processed_files):
        print("Processed data not found; running Phase 2 preprocessing...")
        from src.data import load_raw_data, prepare_datasets, save_datasets

        raw_df = load_raw_data()
        frames, metadata = prepare_datasets(raw_df, random_state=args.seed)
        save_datasets(frames, metadata)
        print("Preprocessing complete.")

    metadata = json.loads(
        (DATA_DIR / "preprocessing_metadata.json").read_text(encoding="utf-8")
    )
    cat_columns = [f"{column}_code" for column in CATEGORICAL_FEATURES]
    num_columns = [
        column for column in metadata["nn_feature_columns"] if column not in cat_columns
    ]
    expected_features = set(metadata["nn_feature_columns"])
    if set(cat_columns + num_columns) != expected_features:
        raise RuntimeError("Feature split does not match preprocessing metadata")

    cat_cardinalities = {
        f"{column}_code": int(metadata["categorical_features"][column]["cardinality"])
        for column in CATEGORICAL_FEATURES
    }
    embedding_dims = {
        f"{column}_code": int(metadata["categorical_features"][column]["embedding_dim"])
        for column in CATEGORICAL_FEATURES
    }

    frames = {
        split: pd.read_parquet(DATA_DIR / f"{split}.parquet")
        for split in ("train", "val")
    }
    tensors = {
        split: build_tensors(frame, cat_columns, num_columns)
        for split, frame in frames.items()
    }
    datasets = {
        split: TensorDataset(*tensor_tuple)
        for split, tensor_tuple in tensors.items()
    }

    log_lines: list[str] = [
        f"Phase 3 training log | {datetime.now().isoformat(timespec='seconds')}",
        f"device={device} | max_epochs={args.max_epochs} | patience={args.patience} | seed={args.seed}",
        f"train_rows={len(frames['train'])} | val_rows={len(frames['val'])} | "
        f"features={len(metadata['nn_feature_columns'])}",
    ]

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for name, loss_name, batch_size, hidden_dims, residual in EXPERIMENTS:
        try:
            result = train_experiment(
                name=name,
                loss_name=loss_name,
                batch_size=batch_size,
                hidden_dims=hidden_dims,
                residual=residual,
                train_dataset=datasets["train"],
                val_dataset=datasets["val"],
                cat_columns=cat_columns,
                num_columns=num_columns,
                cat_cardinalities=cat_cardinalities,
                embedding_dims=embedding_dims,
                device=device,
                max_epochs=args.max_epochs,
                patience=args.patience,
                seed=args.seed,
                log_lines=log_lines,
            )
            results.append(result)
        except RuntimeError as error:
            message = f"FAILED {name}: {error}"
            print(message)
            log_lines.append(message)
            failures.append({"name": name, "error": str(error)})

    if not results:
        raise RuntimeError("All Phase 3 experiments failed")

    best = min(results, key=lambda result: result["best_val_mape"])
    best_config = {
        "cat_columns": cat_columns,
        "num_columns": num_columns,
        "cat_cardinalities": cat_cardinalities,
        "embedding_dims": embedding_dims,
        "hidden_dims": best["hidden_dims"],
        "residual": best["residual"],
        "dropout": DROPOUT,
        "output_bias": best["output_bias"],
        "target_column": "precio_millones",
        "target_scale_to_cop": 1_000_000,
        "target_transform": TARGET_TRANSFORM,
        "selection_metric": "val_mape",
        "loss": best["loss"],
        "batch_size": best["batch_size"],
        "best_epoch": best["best_epoch"],
        "best_val_rmse_cop": best["best_val_rmse"],
        "best_val_mae_cop": best["best_val_mae"],
        "best_val_mape": best["best_val_mape"],
        "random_state": args.seed,
        "feature_columns": metadata["nn_feature_columns"],
    }
    torch.save(
        {"state_dict": best["model"].state_dict(), "config": best_config},
        MODEL_PATH,
    )
    MODEL_CONFIG_PATH.write_text(
        json.dumps(best_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    history_payload = {
        result["name"]: {
            "loss": result["loss"],
            "batch_size": result["batch_size"],
            "hidden_dims": result["hidden_dims"],
            "residual": result["residual"],
            "best_epoch": result["best_epoch"],
            "epochs_run": result["epochs_run"],
            "best_val_rmse_cop": result["best_val_rmse"],
            "best_val_mae_cop": result["best_val_mae"],
            "best_val_mape": result["best_val_mape"],
            "best_val_loss": result["best_val_loss"],
            "train_time_seconds": result["train_time_seconds"],
            "parameter_count": result["parameter_count"],
            "history": result["history"],
        }
        for result in results
    }
    history_payload["_failures"] = failures
    HISTORY_PATH.write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )

    plot_best_curve(best, LOSS_CURVE_PATH)
    plot_comparison(results, VAL_RMSE_PATH)

    best_mse = min(
        (result for result in results if result["loss"] == "mse"),
        key=lambda result: result["best_val_mape"],
        default=None,
    )
    best_huber = min(
        (result for result in results if result["loss"] == "huber"),
        key=lambda result: result["best_val_mape"],
        default=None,
    )
    if best["loss"] == "huber":
        loss_justification = (
            "Huber won: in log1p space its linear region limits extreme relative "
            "errors, which improved validation MAPE."
        )
    else:
        loss_justification = (
            "MSE won: with the log1p target it already optimises relative error, "
            "and Huber's linear region did not improve validation MAPE."
        )

    report: list[str] = [
        "=" * LINE_WIDTH,
        "FASECOLDA - PHASE 3 TRAINING REPORT",
        "=" * LINE_WIDTH,
        f"Generated at        : {datetime.now().isoformat(timespec='seconds')}",
        f"Device              : {device} | threads={torch.get_num_threads()}",
        f"Train rows          : {len(frames['train']):,}",
        f"Validation rows     : {len(frames['val']):,}",
        f"Test rows           : reserved for Phase 4 (not used here)",
        f"Target              : precio_millones; training target = log1p(precio_millones); "
        f"metrics back-transformed to COP",
        f"Features            : {len(metadata['nn_feature_columns'])} "
        f"({len(cat_columns)} categorical embeddings + {len(num_columns)} numeric/ordinal/binary/zero)",
        f"Architecture (best) : embeddings -> "
        + " -> ".join(str(width) for width in best["hidden_dims"])
        + f" -> 1 | ReLU | residual={best['residual']} | dropout={DROPOUT}",
        f"Optimizer           : Adam lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}",
        f"Scheduler           : ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5)",
        f"Early stopping      : val MAPE (back-transformed), patience={args.patience}, "
        f"max_epochs={args.max_epochs}",
        "",
        "=" * LINE_WIDTH,
        "EXPERIMENTS",
        "=" * LINE_WIDTH,
        f"{'name':<13}{'hidden':<22}{'res':<5}{'loss':<7}{'batch':>6}{'best_ep':>9}{'epochs':>8}"
        f"{'val_RMSE_COP':>18}{'val_MAE_COP':>17}{'val_MAPE':>10}{'time_s':>9}{'params':>9}",
    ]
    for result in sorted(results, key=lambda item: item["best_val_mape"]):
        report.append(
            f"{result['name']:<13}{format_hidden(result['hidden_dims']):<22}"
            f"{'yes' if result['residual'] else 'no':<5}"
            f"{result['loss']:<7}{result['batch_size']:>6}"
            f"{result['best_epoch']:>9}{result['epochs_run']:>8}"
            f"{fmt_cop(result['best_val_rmse']):>18}"
            f"{fmt_cop(result['best_val_mae']):>17}"
            f"{result['best_val_mape']:>9.2f}%"
            f"{result['train_time_seconds']:>9.1f}"
            f"{result['parameter_count']:>9,}"
        )
    if failures:
        report.append("")
        report.append("FAILED RUNS:")
        for failure in failures:
            report.append(f"  {failure['name']}: {failure['error']}")

    report.extend(
        [
            "",
            "=" * LINE_WIDTH,
            "BEST MODEL",
            "=" * LINE_WIDTH,
            f"Run                 : {best['name']}",
            f"Loss                : {best['loss']} on log1p(target) "
            f"(Huber delta={HUBER_DELTA})",
            f"Batch size          : {best['batch_size']}",
            f"Best epoch          : {best['best_epoch']} / {best['epochs_run']}",
            f"Validation MAPE     : {best['best_val_mape']:.2f}% (selection metric)",
            f"Validation RMSE     : {fmt_cop(best['best_val_rmse'])} COP "
            f"({best['best_val_rmse'] / 1_000_000:.2f}M)",
            f"Validation MAE      : {fmt_cop(best['best_val_mae'])} COP "
            f"({best['best_val_mae'] / 1_000_000:.2f}M)",
            f"Trainable parameters: {best['parameter_count']:,}",
            f"Training time       : {best['train_time_seconds']:.1f}s",
            "",
            f"Loss choice: {loss_justification}",
        ]
    )
    if best_mse is not None and best_huber is not None:
        report.append(
            f"Best MSE run        : {best_mse['name']} | val MAPE "
            f"{best_mse['best_val_mape']:.2f}% | val RMSE "
            f"{fmt_cop(best_mse['best_val_rmse'])} COP"
        )
        report.append(
            f"Best Huber run      : {best_huber['name']} | val MAPE "
            f"{best_huber['best_val_mape']:.2f}% | val RMSE "
            f"{fmt_cop(best_huber['best_val_rmse'])} COP"
        )

    best_mae_result = min(results, key=lambda result: result["best_val_mae"])
    best_rmse_result = min(results, key=lambda result: result["best_val_rmse"])
    best_mape_result = min(results, key=lambda result: result["best_val_mape"])
    report.extend(
        [
            "",
            "Selection metric    : validation MAPE on back-transformed predictions "
            "(the objective of this iteration).",
            "Metric tradeoff:",
            f"  lowest MAPE: {best_mape_result['name']} | {fmt_cop(best_mape_result['best_val_rmse'])} COP | "
            f"MAE {fmt_cop(best_mape_result['best_val_mae'])} COP | MAPE {best_mape_result['best_val_mape']:.2f}%",
            f"  lowest RMSE: {best_rmse_result['name']} | {fmt_cop(best_rmse_result['best_val_rmse'])} COP | "
            f"MAE {fmt_cop(best_rmse_result['best_val_mae'])} COP | MAPE {best_rmse_result['best_val_mape']:.2f}%",
            f"  lowest MAE : {best_mae_result['name']} | {fmt_cop(best_mae_result['best_val_rmse'])} COP | "
            f"MAE {fmt_cop(best_mae_result['best_val_mae'])} COP | MAPE {best_mae_result['best_val_mape']:.2f}%",
        ]
    )
    if best_huber is not None:
        delta_rmse = (best_huber["best_val_rmse"] / best["best_val_rmse"] - 1) * 100
        delta_mae = (best_huber["best_val_mae"] / best["best_val_mae"] - 1) * 100
        delta_mape = best_huber["best_val_mape"] - best["best_val_mape"]
        report.append(
            f"  best Huber by MAPE ({best_huber['name']}) vs best model: "
            f"RMSE {delta_rmse:+.1f}% | MAE {delta_mae:+.1f}% | MAPE {delta_mape:+.2f} pp"
        )
    best_huber_mae = min(
        (result for result in results if result["loss"] == "huber"),
        key=lambda result: result["best_val_mae"],
        default=None,
    )
    if best_huber_mae is not None:
        delta_rmse = (best_huber_mae["best_val_rmse"] / best["best_val_rmse"] - 1) * 100
        delta_mae = (best_huber_mae["best_val_mae"] / best["best_val_mae"] - 1) * 100
        delta_mape = best_huber_mae["best_val_mape"] - best["best_val_mape"]
        report.append(
            f"  best Huber by MAE ({best_huber_mae['name']}) vs best model: "
            f"RMSE {delta_rmse:+.1f}% | MAE {delta_mae:+.1f}% | MAPE {delta_mape:+.2f} pp"
        )
    report.extend(
        [
            "",
            "=" * LINE_WIDTH,
            "SAVED ARTIFACTS",
            "=" * LINE_WIDTH,
            f"Model               : {MODEL_PATH.relative_to(PROJECT_ROOT)}",
            f"Model config        : {MODEL_CONFIG_PATH.relative_to(PROJECT_ROOT)}",
            f"Training history    : {HISTORY_PATH.relative_to(PROJECT_ROOT)}",
            f"Loss curve          : {LOSS_CURVE_PATH.relative_to(PROJECT_ROOT)}",
            f"Experiment curves   : {VAL_RMSE_PATH.relative_to(PROJECT_ROOT)}",
            f"Training log        : {LOG_PATH.relative_to(PROJECT_ROOT)}",
            "",
            "=" * LINE_WIDTH,
            "NOTES",
            "=" * LINE_WIDTH,
            "- The training target is log1p(precio_millones); MSE/Huber are computed in that space.",
            "- Validation metrics back-transform predictions with expm1; the inference floor is not used for selection.",
            "- Early stopping and the scheduler monitor validation MAPE (the objective of this iteration).",
            "- RMSE and MAE are still reported to expose the absolute-error tradeoff.",
            "- The test split was not touched in Phase 3; it is reserved for Phase 4 evaluation.",
            "- PyTorch CPU was used; the dataset and MLP are small enough that the GPU is not needed.",
            "",
            "=" * LINE_WIDTH,
            "END OF REPORT",
            "=" * LINE_WIDTH,
        ]
    )

    text = "\n".join(report) + "\n"
    REPORT_PATH.write_text(text, encoding="utf-8")
    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()

"""Shared evaluation utilities for the 5.4 molecular baselines."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from Chemprompt.utils.data_splitter import DataSplitter
from Chemprompt.utils.metrics import get_metric_scores


def infer_task_type(y) -> str:
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] > 1:
        return "multilabel"
    flat = y.reshape(-1)
    unique = np.unique(flat)
    if len(unique) <= 2 and set(unique.tolist()).issubset({0, 1}):
        return "classification"
    return "regression"


def metric_names(task_type: str) -> list[str]:
    if task_type == "regression":
        return ["rmse", "r2", "pearson", "spearman"]
    if task_type == "classification":
        return [
            "accuracy", "balanced_accuracy", "f1_macro", "precision_macro",
            "recall_macro", "roc_auc",
        ]
    return [
        "accuracy_micro", "accuracy_macro", "f1_micro", "f1_macro",
        "f1_micro_macro", "precision_micro", "precision_macro",
        "recall_micro", "recall_macro", "hamming_loss",
        "roc_auc_micro", "roc_auc_macro", "pr_auc_micro", "pr_auc_macro",
    ]


def evaluate_arrays(
    task_type: str,
    y_true,
    y_pred,
    y_score=None,
    y_reference=None,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if task_type == "classification":
        y_true, y_pred = y_true.reshape(-1), y_pred.reshape(-1)
        if y_score is not None:
            y_score = np.asarray(y_score).reshape(-1)
    try:
        return {
            name: float(value)
            for name, value in get_metric_scores(
                metric_names(task_type),
                y_true,
                y_pred,
                y_score=y_score,
                task_type=task_type,
                y_reference=y_reference,
            ).items()
        }
    except (ValueError, TypeError):
        return {name: float("nan") for name in metric_names(task_type)}


def outer_split_indices(smiles, y, split_method: str, n_splits: int, random_seed: int):
    split_x = smiles if split_method == "scaffold" else np.arange(len(smiles))
    splitter = DataSplitter(split_x, y, num_folds=n_splits, random_seed=random_seed)
    yield from splitter.get_split_indices(split_method, infer_task_type(y))


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return requested


def prediction_rows(fold: int, smiles: Sequence[str], y_true, y_pred) -> list[dict]:
    rows = []
    for smi, truth, pred in zip(smiles, np.asarray(y_true), np.asarray(y_pred)):
        rows.append({
            "fold": fold,
            "smiles": str(smi),
            "ground_truth": json.dumps(np.asarray(truth).reshape(-1).tolist()),
            "prediction": json.dumps(np.asarray(pred).reshape(-1).tolist()),
        })
    return rows


def save_experiment_tables(
    result_dir: Path | str,
    metric_rows: list[dict],
    predictions: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    metric_frame = pd.DataFrame(metric_rows)
    prediction_frame = pd.DataFrame(predictions)
    metric_frame.to_csv(result_dir / "fold_metrics.csv", index=False)
    prediction_frame.to_csv(result_dir / "predictions.csv", index=False)

    identifiers = {
        "dataset", "split_method", "model", "task_type", "fold", "run_id",
        "outer_train_size", "train_size", "validation_size", "test_size",
        "descriptor_count", "llm_used",
    }
    numeric_metrics = [
        col for col in metric_frame.select_dtypes(include=[np.number]).columns
        if col not in identifiers
    ]
    group_cols = ["dataset", "split_method", "model", "task_type"]
    for optional_col in ("scaling_method", "scaler", "descriptor_scope", "graph_model", "downstream_model"):
        if optional_col in metric_frame.columns and optional_col not in group_cols:
            group_cols.append(optional_col)
    if not metric_frame.empty and numeric_metrics:
        summary = metric_frame.groupby(group_cols, dropna=False)[numeric_metrics].agg(
            ["mean", "std"]
        )
        summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
        summary.reset_index().to_csv(result_dir / "summary.csv", index=False)
    return metric_frame, prediction_frame

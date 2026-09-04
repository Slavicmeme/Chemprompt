"""Selectable D-MPNN/AttentiveFP graph baseline runner."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from Chemprompt.data.data_loader import DataLoader
from Chemprompt.models.attentivefp_model import AttentiveFPModel
from Chemprompt.models.baseline_utils import (
    infer_task_type,
    outer_split_indices,
    prediction_rows,
    save_experiment_tables,
)
from Chemprompt.models.dmpnn_model import ChempropDMPNNModel


GRAPH_MODEL_ALIASES = {
    "mpnn": "D-MPNN",
    "dmpnn": "D-MPNN",
    "d-mpnn": "D-MPNN",
    "chemprop": "D-MPNN",
    "chemprop-dmpnn": "D-MPNN",
    "attentivefp": "AttentiveFP",
    "attentive_fp": "AttentiveFP",
}


def normalize_graph_model_name(name: str) -> str:
    key = str(name).strip().lower().replace(" ", "")
    if key not in GRAPH_MODEL_ALIASES:
        raise ValueError(
            f"Unsupported graph model {name!r}. Choose D-MPNN or AttentiveFP."
        )
    return GRAPH_MODEL_ALIASES[key]


def create_graph_model(name: str, task_type: str, **kwargs):
    normalized = normalize_graph_model_name(name)
    if normalized == "D-MPNN":
        return ChempropDMPNNModel(task_type=task_type, **kwargs)
    return AttentiveFPModel(task_type=task_type, **kwargs)


def run_graph_baselines(
    datasets: Sequence[str],
    model_names: Sequence[str] = ("D-MPNN", "AttentiveFP"),
    split_methods: Sequence[str] = ("kfold", "scaffold"),
    folds: Sequence[int] = (1, 2, 3, 4, 5),
    n_splits: int = 5,
    random_seed: int = 42,
    device: str = "cuda:0",
    save_pth: bool = False,
    checkpoint_root: Path | str = "./model",
    result_root: Path | str = "./result/additional_baselines/graph",
    model_params: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Train selected graph models with shared outer split/fold indices."""
    normalized_models = [normalize_graph_model_name(name) for name in model_names]
    requested_folds = {int(fold) for fold in folds}
    model_params = model_params or {}
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(result_root) / run_id
    metric_rows, predictions = [], []
    loader = DataLoader()

    for dataset in datasets:
        smiles, y = loader.load_dataset(dataset)
        smiles, y = np.asarray(smiles), np.asarray(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        task_type = infer_task_type(y)
        for split_method in split_methods:
            for fold, (outer_train_idx, test_idx) in enumerate(
                outer_split_indices(smiles, y, split_method, n_splits, random_seed), start=1
            ):
                if fold not in requested_folds:
                    continue
                train_smiles, train_y = smiles[outer_train_idx], y[outer_train_idx]
                test_smiles, test_y = smiles[test_idx], y[test_idx]

                for model_name in normalized_models:
                    params = {
                        "device": device,
                        "random_seed": random_seed,
                        "save_pth": save_pth,
                        "checkpoint_dir": Path(checkpoint_root) / model_name,
                        **model_params.get(model_name, model_params.get(model_name.lower(), {})),
                    }
                    model = create_graph_model(model_name, task_type, **params)
                    experiment_name = (
                        f"{model_name}_{dataset}_{split_method}_fold{fold}_{task_type}"
                    )
                    y_pred, _, metrics, checkpoint_path = model.fit_predict(
                        train_smiles=train_smiles.tolist(),
                        train_y=train_y,
                        test_smiles=test_smiles.tolist(),
                        test_y=test_y,
                        checkpoint_name=experiment_name,
                    )
                    metric_rows.append({
                        "run_id": run_id,
                        "dataset": dataset,
                        "split_method": split_method,
                        "fold": fold,
                        "model": model_name,
                        "task_type": task_type,
                        "train_size": len(outer_train_idx),
                        "validation_size": 0,
                        "test_size": len(test_idx),
                        "selection_protocol": "outer_train_metric_no_validation_holdout",
                        "regression_metric_scale": (
                            "outer_test_zscore" if task_type == "regression" else "none"
                        ),
                        "checkpoint_path": checkpoint_path or "",
                        **metrics,
                    })
                    for row in prediction_rows(fold, test_smiles, test_y, y_pred):
                        row.update({
                            "dataset": dataset,
                            "split_method": split_method,
                            "model": model_name,
                            "task_type": task_type,
                        })
                        predictions.append(row)
                    save_experiment_tables(run_dir, metric_rows, predictions)

    metrics, _ = save_experiment_tables(run_dir, metric_rows, predictions)
    print(f"Saved graph baseline results to {run_dir}")
    return metrics

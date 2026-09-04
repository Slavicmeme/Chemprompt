"""Graph embedding baselines followed by classical ML models."""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from Chemprompt.data.data_loader import DataLoader
from Chemprompt.models.attentivefp_model import AttentiveFPModel
from Chemprompt.models.baseline_utils import (
    evaluate_arrays,
    infer_task_type,
    outer_split_indices,
    prediction_rows,
    save_experiment_tables,
    set_global_seed,
)
from Chemprompt.models.descriptor_baseline_model import (
    _fit_target,
    _make_estimator,
    _normalize_model,
    _probability_scores,
)
from Chemprompt.models.dmpnn_model import ChempropDMPNNModel
from Chemprompt.models.graph_model import normalize_graph_model_name


def _last_linear(module: torch.nn.Module) -> torch.nn.Linear:
    linears = [child for child in module.modules() if isinstance(child, torch.nn.Linear)]
    if not linears:
        raise RuntimeError("Could not find a final Linear layer for graph embedding extraction.")
    return linears[-1]


def _forward_with_embedding(model, batch, final_linear):
    captured = {}

    def _capture(_module, inputs):
        captured["embedding"] = inputs[0].detach()

    handle = final_linear.register_forward_pre_hook(_capture)
    try:
        output = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    finally:
        handle.remove()
    if "embedding" not in captured:
        raise RuntimeError("AttentiveFP forward pass did not expose graph embeddings.")
    return output, captured["embedding"]


def _attentivefp_train_embeddings(
    train_smiles,
    train_y,
    test_smiles,
    test_y,
    task_type: str,
    params: dict,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    model_wrapper = AttentiveFPModel(task_type=task_type, **params)
    _, DataLoader, PyGAttentiveFP = model_wrapper._require_pyg()
    set_global_seed(model_wrapper.random_seed)

    train_y = np.asarray(train_y, dtype=np.float32)
    test_y = np.asarray(test_y, dtype=np.float32)
    if train_y.ndim == 1:
        train_y = train_y.reshape(-1, 1)

    target_mean, target_std = None, None
    graph_train_y = train_y
    if task_type == "regression":
        target_mean = train_y.mean(axis=0, keepdims=True)
        target_std = train_y.std(axis=0, keepdims=True)
        target_std[target_std == 0] = 1.0
        graph_train_y = (train_y - target_mean) / target_std

    train_graphs = model_wrapper._graphs(train_smiles, graph_train_y)
    generator = torch.Generator().manual_seed(model_wrapper.random_seed)
    train_loader = DataLoader(
        train_graphs,
        batch_size=model_wrapper.batch_size,
        shuffle=True,
        generator=generator,
    )
    train_eval_loader = DataLoader(train_graphs, batch_size=model_wrapper.batch_size, shuffle=False)

    in_channels = train_graphs[0].x.shape[1]
    edge_dim = train_graphs[0].edge_attr.shape[1]
    out_channels = train_y.shape[1]
    graph_model = PyGAttentiveFP(
        in_channels=in_channels,
        hidden_channels=model_wrapper.hidden_channels,
        out_channels=out_channels,
        edge_dim=edge_dim,
        num_layers=model_wrapper.num_layers,
        num_timesteps=model_wrapper.num_timesteps,
        dropout=model_wrapper.dropout,
    ).to(model_wrapper.device)
    optimizer = torch.optim.AdamW(
        graph_model.parameters(),
        lr=model_wrapper.learning_rate,
        weight_decay=model_wrapper.weight_decay,
    )

    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, model_wrapper.epochs + 1):
        graph_model.train()
        total_loss, graph_count = 0.0, 0
        for batch in train_loader:
            batch = batch.to(model_wrapper.device)
            optimizer.zero_grad()
            output = graph_model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = model_wrapper._loss(output, batch.y.view(output.shape))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * batch.num_graphs
            graph_count += batch.num_graphs
        train_loss = total_loss / max(graph_count, 1)
        if train_loss < best_loss:
            best_loss = train_loss
            best_state = copy.deepcopy(graph_model.state_dict())
            best_epoch = epoch
    if best_state is not None:
        graph_model.load_state_dict(best_state)

    test_y = np.asarray(test_y, dtype=np.float32)
    if test_y.ndim == 1:
        test_y = test_y.reshape(-1, 1)
    test_graphs = model_wrapper._graphs(test_smiles, test_y)
    test_loader = DataLoader(test_graphs, batch_size=model_wrapper.batch_size, shuffle=False)
    final_linear = _last_linear(graph_model)

    def collect(loader):
        embeddings, raw_outputs = [], []
        graph_model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(model_wrapper.device)
                output, embedding = _forward_with_embedding(graph_model, batch, final_linear)
                embeddings.append(embedding.cpu().numpy())
                raw_outputs.append(output.detach().cpu().numpy())
        return np.concatenate(embeddings, axis=0), np.concatenate(raw_outputs, axis=0)

    train_embeddings, _ = collect(train_eval_loader)
    test_embeddings, raw_test_output = collect(test_loader)
    if task_type == "regression":
        graph_y_pred = raw_test_output * target_std + target_mean
        graph_y_score = None
    else:
        graph_y_score = 1.0 / (1.0 + np.exp(-raw_test_output))
        graph_y_pred = (graph_y_score >= 0.5).astype(int)
    graph_metrics = evaluate_arrays(
        task_type, test_y, graph_y_pred, graph_y_score, y_reference=test_y
    )
    metadata = {
        "embedding_dim": int(train_embeddings.shape[1]),
        "best_epoch": int(best_epoch),
        "best_train_loss": float(best_loss),
        "graph_metrics": graph_metrics,
    }
    return train_embeddings, test_embeddings, metadata


def _extract_graph_embeddings(
    graph_model_name: str,
    train_smiles,
    train_y,
    test_smiles,
    test_y,
    task_type: str,
    params: dict,
):
    normalized = normalize_graph_model_name(graph_model_name)
    if normalized == "AttentiveFP":
        params.pop("checkpoint_name", None)
        params.pop("adapter_dir", None)
        params.pop("fingerprint_type", None)
        return _attentivefp_train_embeddings(
            train_smiles, train_y, test_smiles, test_y, task_type, params
        )
    if normalized == "D-MPNN":
        checkpoint_name = params.pop("checkpoint_name")
        fingerprint_type = params.pop("fingerprint_type", "MPN")
        model_wrapper = ChempropDMPNNModel(task_type=task_type, **params)
        adapter_path, graph_metrics, adapter_metadata = model_wrapper.fit_adapter(
            train_smiles=train_smiles,
            train_y=train_y,
            checkpoint_name=checkpoint_name,
        )
        train_embeddings = model_wrapper.extract_embeddings(
            adapter_path, train_smiles, fingerprint_type=fingerprint_type
        )
        test_embeddings = model_wrapper.extract_embeddings(
            adapter_path, test_smiles, fingerprint_type=fingerprint_type
        )
        metadata = {
            "embedding_dim": int(train_embeddings.shape[1]),
            "best_epoch": np.nan,
            "best_train_loss": np.nan,
            "graph_metrics": graph_metrics,
            "adapter_path": adapter_path,
            "adapter_metadata_path": adapter_metadata.get("metadata_path", ""),
            "fingerprint_type": fingerprint_type,
        }
        return train_embeddings, test_embeddings, metadata
    raise ValueError(f"Unsupported graph model for embedding extraction: {graph_model_name}")


def run_graph_embedding_baselines(
    datasets: Sequence[str],
    graph_model_names: Sequence[str] = ("AttentiveFP",),
    downstream_models: Sequence[str] = ("Ridge", "XGBoost", "RF"),
    split_methods: Sequence[str] = ("kfold", "scaffold"),
    folds: Sequence[int] = (1, 2, 3, 4, 5),
    n_splits: int = 5,
    random_seed: int = 42,
    device: str = "cuda:0",
    result_root: Path | str = "./result/additional_baselines/graph_embeddings",
    adapter_root: Path | str = "./MPNN_adapter",
    graph_model_params: dict[str, dict] | None = None,
    downstream_model_params: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Train graph encoders, save fold embeddings, then fit Ridge/XGBoost/RF."""
    graph_model_params = graph_model_params or {}
    downstream_model_params = downstream_model_params or {}
    graph_models = [normalize_graph_model_name(name) for name in graph_model_names]
    downstream = [_normalize_model(name) for name in downstream_models]
    requested_folds = {int(fold) for fold in folds}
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
            for fold, (train_idx, test_idx) in enumerate(
                outer_split_indices(smiles, y, split_method, n_splits, random_seed),
                start=1,
            ):
                if fold not in requested_folds:
                    continue
                train_smiles, test_smiles = smiles[train_idx].tolist(), smiles[test_idx].tolist()
                train_y, test_y = y[train_idx], y[test_idx]

                for graph_model in graph_models:
                    experiment_name = (
                        f"{graph_model}_{dataset}_{split_method}_fold{fold}_{task_type}"
                    )
                    params = {
                        "device": device,
                        "random_seed": random_seed,
                        "checkpoint_name": experiment_name,
                        "adapter_dir": Path(adapter_root) / graph_model,
                        **graph_model_params.get(graph_model, graph_model_params.get(graph_model.lower(), {})),
                    }
                    train_embeddings, test_embeddings, graph_meta = _extract_graph_embeddings(
                        graph_model,
                        train_smiles,
                        train_y,
                        test_smiles,
                        test_y,
                        task_type,
                        params,
                    )

                    fold_dir = run_dir / graph_model / dataset / split_method / f"fold_{fold}"
                    fold_dir.mkdir(parents=True, exist_ok=True)
                    ordered_embeddings = np.empty(
                        (len(smiles), train_embeddings.shape[1]), dtype=train_embeddings.dtype
                    )
                    ordered_embeddings[train_idx] = train_embeddings
                    ordered_embeddings[test_idx] = test_embeddings
                    np.save(fold_dir / "embeddings.npy", ordered_embeddings)
                    np.save(fold_dir / "train_embeddings.npy", train_embeddings)
                    np.save(fold_dir / "test_embeddings.npy", test_embeddings)
                    pd.DataFrame({"train_index": train_idx}).to_csv(
                        fold_dir / "train_indices.csv", index=False
                    )
                    pd.DataFrame({"test_index": test_idx}).to_csv(
                        fold_dir / "test_indices.csv", index=False
                    )

                    for model_name in downstream:
                        model_train_x, model_test_x = train_embeddings, test_embeddings
                        scaler_name = "none"
                        if model_name == "Ridge":
                            scaler = StandardScaler()
                            model_train_x = scaler.fit_transform(train_embeddings)
                            model_test_x = scaler.transform(test_embeddings)
                            scaler_name = "StandardScaler(train_only)"
                        estimator = _make_estimator(
                            model_name,
                            task_type,
                            random_seed,
                            downstream_model_params.get(
                                model_name, downstream_model_params.get(model_name.lower(), {})
                            ),
                        )
                        estimator.fit(model_train_x, _fit_target(task_type, train_y))
                        y_pred = estimator.predict(model_test_x)
                        y_score = None if task_type == "regression" else _probability_scores(
                            estimator, model_test_x
                        )
                        metrics = evaluate_arrays(
                            task_type, test_y, y_pred, y_score, y_reference=test_y
                        )
                        metric_rows.append({
                            "run_id": run_id,
                            "dataset": dataset,
                            "split_method": split_method,
                            "fold": fold,
                            "model": f"{graph_model}_embedding_{model_name}",
                            "graph_model": graph_model,
                            "downstream_model": model_name,
                            "task_type": task_type,
                            "train_size": len(train_idx),
                            "validation_size": 0,
                            "test_size": len(test_idx),
                            "embedding_dim": graph_meta["embedding_dim"],
                            "embedding_path": str(fold_dir / "embeddings.npy"),
                            "adapter_path": graph_meta.get("adapter_path", ""),
                            "adapter_metadata_path": graph_meta.get("adapter_metadata_path", ""),
                            "fingerprint_type": graph_meta.get("fingerprint_type", ""),
                            "scaler": scaler_name,
                            "selection_protocol": "outer_train_graph_encoder_no_validation_holdout",
                            "regression_metric_scale": (
                                "outer_test_zscore" if task_type == "regression" else "none"
                            ),
                            "graph_best_epoch": graph_meta["best_epoch"],
                            "graph_best_train_loss": graph_meta["best_train_loss"],
                            **metrics,
                        })
                        for row in prediction_rows(fold, smiles[test_idx], test_y, y_pred):
                            row.update({
                                "dataset": dataset,
                                "split_method": split_method,
                                "model": f"{graph_model}_embedding_{model_name}",
                                "graph_model": graph_model,
                                "downstream_model": model_name,
                                "task_type": task_type,
                            })
                            predictions.append(row)
                        save_experiment_tables(run_dir, metric_rows, predictions)

    metrics, _ = save_experiment_tables(run_dir, metric_rows, predictions)
    print(f"Saved graph embedding baseline results to {run_dir}")
    return metrics

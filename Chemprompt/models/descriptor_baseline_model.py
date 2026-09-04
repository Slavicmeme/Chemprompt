"""Full RDKit descriptor baselines with duplicate descriptors retained."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, Normalizer, RobustScaler, StandardScaler

from Chemprompt.data.data_loader import DataLoader
from Chemprompt.embeddings.full_descriptors_embedding import LLMModel
from Chemprompt.models.baseline_utils import (
    evaluate_arrays,
    infer_task_type,
    outer_split_indices,
    prediction_rows,
    save_experiment_tables,
)


DESCRIPTOR_SOURCE_ALIASES = {
    "rdkit": "rdkit",
    "rdkit_with_duplicates": "rdkit",
    "mordred": "mordred",
    "deepchem_mordred": "mordred",
    "mordred_random": "mordred_random",
    "random_mordred": "mordred_random",
    "modred_random": "mordred_random",
    "random_modred": "mordred_random",
    "deepchem_mordred_random": "mordred_random",
    "rdkit_mordred": "rdkit_mordred",
    "mordred_rdkit": "rdkit_mordred",
    "all": "rdkit_mordred",
    "all_available": "rdkit_mordred",
}

MORDRED_RANDOM_SEED = 42


MODEL_ALIASES = {
    "ridge": "Ridge",
    "xgboost": "XGBoost",
    "xgb": "XGBoost",
    "rf": "RF",
    "randomforest": "RF",
    "random_forest": "RF",
}

SCALING_ALIASES = {
    "vanilla": "vanilla",
    "vanila": "vanilla",
    "valina": "vanilla",
    "none": "vanilla",
    "raw": "vanilla",
    "minmax": "minmax",
    "min_max": "minmax",
    "standard": "standard",
    "standardscaler": "standard",
    "zscore": "standard",
    "robust": "robust",
    "maxabs": "maxabs",
    "max_abs": "maxabs",
    "unit": "unit_vector",
    "unitvector": "unit_vector",
    "unit_vector": "unit_vector",
    "normalize": "unit_vector",
    "normalizer": "unit_vector",
    "log": "log",
    "signed_log": "log",
}

SCALING_LABELS = {
    "vanilla": "vanilla",
    "minmax": "MinMaxScaler(train_only)",
    "standard": "StandardScaler(train_only)",
    "robust": "RobustScaler(train_only)",
    "maxabs": "MaxAbsScaler(train_only)",
    "unit_vector": "Normalizer(l2)",
    "log": "signed_log1p",
}


def _normalize_descriptor_source(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_").replace(" ", "")
    if key not in DESCRIPTOR_SOURCE_ALIASES:
        raise ValueError(
            f"Unsupported descriptor source: {name}. "
            f"Choose from {sorted(set(DESCRIPTOR_SOURCE_ALIASES.values()))}."
        )
    return DESCRIPTOR_SOURCE_ALIASES[key]


def _normalize_model(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_").replace(" ", "")
    if key not in MODEL_ALIASES:
        raise ValueError(f"Unsupported descriptor baseline model: {name}")
    return MODEL_ALIASES[key]


def _normalize_scaling_method(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_").replace(" ", "")
    if key not in SCALING_ALIASES:
        raise ValueError(
            f"Unsupported scaling method: {name}. "
            f"Choose from {sorted(set(SCALING_ALIASES.values()))}."
        )
    return SCALING_ALIASES[key]


def _scale_features(
    train_x: np.ndarray, test_x: np.ndarray, method: str, model_name: str
) -> tuple[np.ndarray, np.ndarray, str, float]:
    """Scale only the input feature matrix; estimators and labels are unchanged.

    vanilla preserves the original descriptor baseline behavior:
    Ridge used StandardScaler(train_only), while XGBoost/RF used raw descriptors.
    """
    method = _normalize_scaling_method(method)
    train_x = np.asarray(train_x, dtype=np.float64)
    test_x = np.asarray(test_x, dtype=np.float64)

    if method == "vanilla":
        if model_name == "Ridge":
            scaler = StandardScaler()
            return (
                scaler.fit_transform(train_x),
                scaler.transform(test_x),
                "original_Ridge_StandardScaler(train_only)",
                1e6,
            )
        return train_x, test_x, "original_raw", 1e30
    if method == "log":
        return (
            np.sign(train_x) * np.log1p(np.abs(train_x)),
            np.sign(test_x) * np.log1p(np.abs(test_x)),
            SCALING_LABELS[method],
            1e6,
        )

    scaler_map = {
        "minmax": MinMaxScaler(),
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "maxabs": MaxAbsScaler(),
        "unit_vector": Normalizer(norm="l2"),
    }
    scaler = scaler_map[method]
    if method == "unit_vector":
        return scaler.transform(train_x), scaler.transform(test_x), SCALING_LABELS[method], 1e6
    return scaler.fit_transform(train_x), scaler.transform(test_x), SCALING_LABELS[method], 1e6


def _descriptor_engine(smiles) -> LLMModel:
    """Initialize the duplicate-retaining descriptor pipeline without an LLM."""
    engine = object.__new__(LLMModel)
    engine._descriptor_funcs = OrderedDict()
    engine.property_names = []
    engine.property_funcs = []
    engine._filter_descriptors(list(smiles))
    return engine


def _descriptor_frame(engine: LLMModel, smiles) -> pd.DataFrame:
    flag = [True] * len(engine.property_names)
    rows = [engine._calculate_properties(str(smi), flag) for smi in smiles]
    return pd.DataFrame(rows, columns=engine.property_names).replace(
        [np.inf, -np.inf], np.nan
    )


def _rdkit_descriptor_frame(smiles) -> pd.DataFrame:
    engine = _descriptor_engine(smiles)
    frame = _descriptor_frame(engine, smiles)
    frame.columns = [f"RDKit::{name}" for name in frame.columns]
    return frame


def _mordred_descriptor_frame(smiles) -> pd.DataFrame:
    try:
        import deepchem as dc
    except Exception as exc:
        raise ImportError(
            "Mordred descriptor baseline requires DeepChem's MordredDescriptors. "
            "Install/fix DeepChem, Mordred, and the PyTorch/C++ runtime used by DeepChem."
        ) from exc
    if not hasattr(dc.feat, "MordredDescriptors"):
        raise ImportError(
            "This DeepChem installation does not expose dc.feat.MordredDescriptors."
        )

    featurizer = dc.feat.MordredDescriptors(ignore_3D=True)
    features = featurizer.featurize([str(smi) for smi in smiles])
    values = np.asarray(features, dtype=object)
    if values.ndim == 1:
        values = np.vstack([np.asarray(row, dtype=object).ravel() for row in values])
    values = pd.DataFrame(values).apply(pd.to_numeric, errors="coerce")

    names = getattr(featurizer, "descriptors", None)
    if names is not None and len(names) == values.shape[1]:
        columns = [f"Mordred::{str(name)}" for name in names]
    else:
        columns = [f"Mordred::descriptor_{index}" for index in range(values.shape[1])]
    values.columns = columns
    return values.replace([np.inf, -np.inf], np.nan)


def _mordred_random_descriptor_frame(
    mordred: pd.DataFrame,
    target_count: int,
    random_seed: int = MORDRED_RANDOM_SEED,
) -> pd.DataFrame:
    """Select a reproducible random Mordred subset matching the RDKit descriptor count.

    If Mordred has fewer columns than the RDKit full descriptor count, all Mordred
    columns are retained.
    """
    target_count = int(target_count)
    if target_count <= 0 or mordred.shape[1] <= target_count:
        return mordred.copy()
    rng = np.random.RandomState(int(random_seed))
    selected_indices = sorted(
        rng.choice(np.arange(mordred.shape[1]), size=target_count, replace=False).tolist()
    )
    return mordred.iloc[:, selected_indices].copy()


def _descriptor_frames_by_source(smiles, source: str) -> dict[str, pd.DataFrame]:
    source = _normalize_descriptor_source(source)
    if source == "rdkit":
        return {"rdkit": _rdkit_descriptor_frame(smiles)}
    if source == "mordred":
        return {"mordred": _mordred_descriptor_frame(smiles)}
    if source == "mordred_random":
        rdkit = _rdkit_descriptor_frame(smiles)
        mordred = _mordred_descriptor_frame(smiles)
        return {
            "mordred_random": _mordred_random_descriptor_frame(
                mordred, target_count=rdkit.shape[1], random_seed=MORDRED_RANDOM_SEED
            )
        }
    if source == "rdkit_mordred":
        rdkit = _rdkit_descriptor_frame(smiles)
        mordred = _mordred_descriptor_frame(smiles)
        return {"rdkit_mordred": pd.concat([rdkit, mordred], axis=1)}
    raise ValueError(f"Unsupported descriptor source: {source}")


def _make_estimator(model_name: str, task_type: str, seed: int, params: dict):
    if model_name == "Ridge":
        if task_type == "regression":
            return Ridge(**params)
        base = LogisticRegression(
            penalty="l2", max_iter=1000, random_state=seed, **params
        )
        return base if task_type == "classification" else MultiOutputClassifier(base)
    if model_name == "RF":
        defaults = {"n_estimators": 500, "n_jobs": -1, "random_state": seed}
        defaults.update(params)
        if task_type == "regression":
            return RandomForestRegressor(**defaults)
        base = RandomForestClassifier(**defaults)
        return base if task_type == "classification" else MultiOutputClassifier(base)

    try:
        from xgboost import XGBClassifier, XGBRegressor
    except ImportError as exc:
        raise ImportError("XGBoost descriptor baseline requires the xgboost package.") from exc
    defaults = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_jobs": -1,
        "random_state": seed,
    }
    defaults.update(params)
    if task_type == "regression":
        return XGBRegressor(objective="reg:squarederror", **defaults)
    base = XGBClassifier(eval_metric="logloss", **defaults)
    return base if task_type == "classification" else MultiOutputClassifier(base)


def _fit_target(task_type: str, y):
    y = np.asarray(y)
    return y.reshape(-1) if task_type in {"regression", "classification"} else y


def _probability_scores(estimator, x):
    if not hasattr(estimator, "predict_proba"):
        return None
    probabilities = estimator.predict_proba(x)
    if isinstance(probabilities, list):
        return np.asarray([
            values[:, 1] if values.shape[1] > 1 else values[:, 0]
            for values in probabilities
        ]).T
    if probabilities.ndim == 2 and probabilities.shape[1] == 2:
        return probabilities[:, 1]
    return probabilities


def _finite_feature_matrix(values, limit: float) -> np.ndarray:
    """Keep extreme RDKit outputs finite for sklearn/XGBoost prediction."""
    values = np.asarray(values, dtype=np.float64)
    values = np.nan_to_num(values, nan=0.0, posinf=limit, neginf=-limit)
    return np.clip(values, -limit, limit)


def run_descriptor_baselines(
    datasets: Sequence[str],
    model_names: Sequence[str] = ("Ridge", "XGBoost", "RF"),
    split_methods: Sequence[str] = ("kfold", "scaffold"),
    folds: Sequence[int] = (1, 2, 3, 4, 5),
    n_splits: int = 5,
    random_seed: int = 42,
    result_root: Path | str = "./result/additional_baselines/descriptor_with_duplicates",
    model_params: dict[str, dict] | None = None,
    scaling_methods: Sequence[str] = ("vanilla",),
    descriptor_sources: Sequence[str] = ("rdkit_mordred",),
) -> pd.DataFrame:
    """Evaluate numerical descriptor vectors directly, with no prompt or LLM.

    descriptor_sources can include:
    - rdkit: duplicate-retaining RDKit descriptors from ChemPrompt's descriptor pipeline
    - mordred: DeepChem MordredDescriptors(ignore_3D=True)
    - mordred_random: seed=42 random Mordred subset matching the RDKit descriptor count
    - rdkit_mordred/all: RDKit and Mordred descriptors concatenated
    """
    models = [_normalize_model(name) for name in model_names]
    scaling_methods = [_normalize_scaling_method(name) for name in scaling_methods]
    descriptor_sources = [_normalize_descriptor_source(name) for name in descriptor_sources]
    requested_folds = {int(fold) for fold in folds}
    model_params = model_params or {}
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(result_root) / run_id
    metric_rows, predictions, inventories = [], [], []
    loader = DataLoader()

    for dataset in datasets:
        smiles, y = loader.load_dataset(dataset)
        smiles, y = np.asarray(smiles), np.asarray(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        task_type = infer_task_type(y)
        descriptor_frames = {}
        for descriptor_source in descriptor_sources:
            descriptor_frames.update(_descriptor_frames_by_source(smiles, descriptor_source))

        for descriptor_source, descriptors in descriptor_frames.items():
            descriptor_scope = f"full_{descriptor_source}"
            inventories.extend({
                "dataset": dataset,
                "descriptor_source": descriptor_source,
                "descriptor_scope": descriptor_scope,
                "descriptor": name,
            } for name in descriptors.columns)

            for split_method in split_methods:
                for fold, (train_idx, test_idx) in enumerate(
                    outer_split_indices(smiles, y, split_method, n_splits, random_seed), start=1
                ):
                    if fold not in requested_folds:
                        continue
                    train_frame = descriptors.iloc[train_idx].copy()
                    test_frame = descriptors.iloc[test_idx].copy()
                    train_means = train_frame.mean(axis=0).fillna(0.0)
                    train_x = _finite_feature_matrix(
                        train_frame.fillna(train_means).fillna(0.0).to_numpy(dtype=float),
                        limit=1e30,
                    )
                    test_x = _finite_feature_matrix(
                        test_frame.fillna(train_means).fillna(0.0).to_numpy(dtype=float),
                        limit=1e30,
                    )
                    train_y, test_y = y[train_idx], y[test_idx]

                    for model_name in models:
                        for scaling_method in scaling_methods:
                            model_train_x, model_test_x, scaler_name, finite_limit = _scale_features(
                                train_x, test_x, scaling_method, model_name
                            )
                            model_train_x = _finite_feature_matrix(model_train_x, limit=finite_limit)
                            model_test_x = _finite_feature_matrix(model_test_x, limit=finite_limit)
                            estimator = _make_estimator(
                                model_name,
                                task_type,
                                random_seed,
                                model_params.get(model_name, model_params.get(model_name.lower(), {})),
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
                                "model": model_name,
                                "task_type": task_type,
                                "descriptor_count": train_x.shape[1],
                                "descriptor_source": descriptor_source,
                                "descriptor_scope": descriptor_scope,
                                "scaling_method": scaling_method,
                                "scaler": scaler_name,
                                "llm_used": False,
                                "regression_metric_scale": (
                                    "outer_test_zscore" if task_type == "regression" else "none"
                                ),
                                **metrics,
                            })
                            for row in prediction_rows(fold, smiles[test_idx], test_y, y_pred):
                                row.update({
                                    "dataset": dataset,
                                    "split_method": split_method,
                                    "model": model_name,
                                    "task_type": task_type,
                                    "descriptor_source": descriptor_source,
                                    "descriptor_scope": descriptor_scope,
                                    "scaling_method": scaling_method,
                                })
                                predictions.append(row)
                            save_experiment_tables(run_dir, metric_rows, predictions)


    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(inventories).to_csv(run_dir / "descriptor_inventory.csv", index=False)
    metrics, _ = save_experiment_tables(run_dir, metric_rows, predictions)
    print(f"Saved descriptor baseline results to {run_dir}")
    return metrics

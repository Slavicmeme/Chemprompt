"""Fold-level Wilcoxon tests for the public baseline notebooks."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.metrics import f1_score, mean_squared_error, r2_score
from statsmodels.stats.multitest import multipletests


METRIC_ALIASES = {
    "RMSE": "rmse", "R2": "r2", "PCC": "pearson", "Pearson": "pearson",
    "Spearman": "spearman", "f1_micro": "f1_micro", "f1_macro": "f1_macro",
}


def _array(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value, dtype=float).ravel()
    text = str(value).strip()
    try:
        return np.asarray(ast.literal_eval(text), dtype=float).ravel()
    except Exception:
        text = text.strip("[]")
        return np.asarray([float(token) for token in text.replace(",", " ").split()], dtype=float)


def _identity(path: Path, result_root: Path):
    relative = path.relative_to(result_root)
    parts = relative.parts
    if "finger_print" in parts:
        index = parts.index("finger_print")
        if len(parts) >= index + 6:
            return parts[index + 2], parts[index + 4], parts[index + 3], "Fingerprint"
    if "BERT" in parts:
        index = parts.index("BERT")
        if len(parts) >= index + 5:
            raw = parts[index + 1]
            method = "ChemBERTa" if "chemberta" in raw.lower() else "MolFormer" if "molformer" in raw.lower() else raw
            return parts[index + 2], parts[index + 3], method, "Transformer"
    match = re.match(
        r"predictions_(?P<dataset>.+)_raw_smiles_(?:regression|classification|multilabel)_(?P<split>kfold|scaffold)_(?P<model>lstm|rnn)\\.csv$",
        path.name,
        re.IGNORECASE,
    )
    if match:
        return match.group("dataset"), match.group("split").lower(), match.group("model").upper(), "RNN"
    return None


def _fold_metrics(frame: pd.DataFrame):
    y_true = np.stack([_array(value) for value in frame["GroundTruth"]])
    y_pred = np.stack([_array(value) for value in frame["Prediction"]])
    unique = set(np.unique(y_true[~np.isnan(y_true)]).tolist())
    classification = y_true.shape[1] > 1 or (unique and unique.issubset({0.0, 1.0}))
    if classification:
        true_int, pred_int = y_true.astype(int), y_pred.astype(int)
        return {
            "f1_micro": float(f1_score(true_int, pred_int, average="micro", zero_division=0)),
            "f1_macro": float(f1_score(true_int, pred_int, average="macro", zero_division=0)),
        }
    truth, prediction = y_true.ravel(), y_pred.ravel()
    valid = np.isfinite(truth) & np.isfinite(prediction)
    truth, prediction = truth[valid], prediction[valid]
    test_std = float(np.std(truth))
    return {
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction)) / test_std) if test_std > 0 else np.nan,
        "r2": float(r2_score(truth, prediction)),
        "pearson": float(pearsonr(truth, prediction).statistic) if len(truth) > 1 else np.nan,
        "spearman": float(spearmanr(truth, prediction).statistic) if len(truth) > 1 else np.nan,
    }


def collect_latest_baseline_results(result_root: Path | str) -> pd.DataFrame:
    """Select the newest prediction file for each baseline/dataset/split."""
    result_root = Path(result_root).resolve()
    candidates = []
    for path in result_root.rglob("*.csv"):
        if not (path.name.endswith("_Predictions.csv") or path.name.startswith("predictions_")):
            continue
        identity = _identity(path, result_root)
        if identity is not None:
            candidates.append((*identity, path.stat().st_mtime_ns, path))
    newest = {}
    for dataset, split, method, family, modified, path in candidates:
        key = dataset, split, method, family
        if key not in newest or modified > newest[key][0]:
            newest[key] = modified, path
    rows = []
    for (dataset, split, method, family), (_, path) in sorted(newest.items()):
        frame = pd.read_csv(path)
        required = {"Fold", "GroundTruth", "Prediction"}
        if not required.issubset(frame.columns):
            print(f"[SKIP missing columns] {path}")
            continue
        for fold, fold_frame in frame.groupby("Fold"):
            for metric, value in _fold_metrics(fold_frame).items():
                rows.append({
                    "dataset": dataset, "split_method": split, "fold": int(fold),
                    "downstream_model": "Ridge", "baseline_family": family,
                    "baseline_model": method, "metric": metric, "value": value,
                    "source_file": str(path),
                })
    return pd.DataFrame(rows)


def manual_chemprompt_frame(records) -> pd.DataFrame:
    required = {"dataset", "split_method", "fold", "metric", "value"}
    frame = pd.DataFrame(records)
    if frame.empty:
        return pd.DataFrame(columns=sorted(required | {"downstream_model"}))
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manual ChemPrompt rows are missing columns: {sorted(missing)}")
    frame["downstream_model"] = frame.get("downstream_model", "Ridge")
    frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
    frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    return frame


def run_wilcoxon_tests(baselines: pd.DataFrame, chem_prompt: pd.DataFrame, metrics=None):
    """Pair folds and apply Bonferroni correction within each comparison family."""
    if chem_prompt.empty:
        raise ValueError("CHEMPROMPT_FOLD_RESULTS is empty. Enter one row per fold in the notebook.")
    active_metrics = set(metrics) if metrics is not None else None
    rows, missing = [], []
    group_columns = ["dataset", "split_method", "downstream_model", "baseline_family", "baseline_model", "metric"]
    for key, baseline_group in baselines.groupby(group_columns, dropna=False):
        dataset, split, downstream, family, model, metric = key
        if active_metrics is not None and metric not in active_metrics:
            continue
        ours = chem_prompt[
            chem_prompt["dataset"].eq(dataset)
            & chem_prompt["split_method"].eq(split)
            & chem_prompt["downstream_model"].eq(downstream)
            & chem_prompt["metric"].eq(metric)
        ][["fold", "value"]].rename(columns={"value":"chem_prompt"})
        paired = ours.merge(baseline_group[["fold", "value"]].rename(columns={"value":"baseline"}), on="fold")
        paired = paired.replace([np.inf, -np.inf], np.nan).dropna()
        expected = 5 if split == "kfold" else 3
        if len(paired) != expected:
            missing.append({"dataset":dataset, "split_method":split, "metric":metric, "baseline_model":model, "paired_folds":len(paired), "expected_folds":expected})
            continue
        try:
            statistic, pvalue = wilcoxon(paired["chem_prompt"], paired["baseline"], alternative="two-sided")
        except ValueError:
            statistic, pvalue = 0.0, 1.0
        rows.append({
            "dataset":dataset, "split_method":split, "metric":metric,
            "downstream_model":downstream, "baseline_family":family,
            "baseline_model":model, "statistics":float(statistic), "pvalue":float(pvalue),
            "corrected_pvalue":np.nan, "scipy_wilcoxon":"two-sided", "n_pairs":len(paired),
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        family_columns = ["dataset", "split_method", "metric", "downstream_model"]
        for _, indices in result.groupby(family_columns, dropna=False).groups.items():
            indices = list(indices)
            valid = result.loc[indices, "pvalue"].notna()
            valid_indices = result.loc[indices].index[valid]
            if len(valid_indices):
                result.loc[valid_indices, "corrected_pvalue"] = multipletests(
                    result.loc[valid_indices, "pvalue"].to_numpy(), alpha=0.05, method="bonferroni"
                )[1]
    return result, pd.DataFrame(missing)


def save_statistical_results(baselines, results, missing, output_dir: Path | str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baselines.to_csv(output_dir / "baseline_fold_metrics.csv", index=False)
    results.to_csv(output_dir / "wilcoxon_results.csv", index=False)
    missing.to_csv(output_dir / "missing_pairs.csv", index=False)
    with pd.ExcelWriter(output_dir / "wilcoxon_results.xlsx", engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Wilcoxon", index=False)
        missing.to_excel(writer, sheet_name="Missing pairs", index=False)
        baselines.to_excel(writer, sheet_name="Baseline folds", index=False)
    return output_dir

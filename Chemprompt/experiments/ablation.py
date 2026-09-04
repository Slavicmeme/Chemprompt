"""Shared utilities for GA-descriptor ablation experiments.

Every GA flag is addressed by the complete experimental key
``(dataset, split_method, fold, downstream_model)``.  A missing or ambiguous
flag is treated as an error by default instead of silently borrowing a flag
from another fold or model.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import torch
from sklearn.preprocessing import Normalizer, StandardScaler
from tqdm.auto import tqdm
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors, Fragments, QED

from Chemprompt.data.data_loader import DataLoader
from Chemprompt.embeddings.finger_print import FingerprintGenerator
from Chemprompt.embeddings.full_descriptors_embedding import LLMModel
from Chemprompt.feature_selection.descriptor_selection import descriptor_selection
from Chemprompt.models.randomforest_model import RandomForestModel
from Chemprompt.models.sklearn_model import ScikitLearnModel
from Chemprompt.models.xgboost_model import XGBoostModel
from Chemprompt.utils.data_splitter import DataSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GA_FLAG_CSV = PROJECT_ROOT / "ga_selected_descriptor_flags.csv"
DEFAULT_GA_RESULT_ROOT = (
    PROJECT_ROOT
    / "5.3 Optimization of Descriptor Subsets via Genetic Algorithm"
    / "evolutionary_process"
)

MODEL_CLASSES = {
    "Ridge": ScikitLearnModel,
    "XGBoost": XGBoostModel,
    "RF": RandomForestModel,
}

MODEL_ALIASES = {
    "ridge": "Ridge",
    "xgboost": "XGBoost",
    "xgb": "XGBoost",
    "rf": "RF",
    "randomforest": "RF",
    "random_forest": "RF",
}

SPLIT_ALIASES = {
    "scaffold_balanced": "scaffold",
    "chemprop_scaffold": "scaffold",
}

EXPERIMENT_MODES = {
    "ga_descriptor_ml",
    "descriptor_only_embedding",
    "fingerprint_descriptor",
    "representation_prompt",
    "shuffled_descriptor_names",
}


def normalize_model_name(name: str) -> str:
    normalized = str(name).strip().replace("-", "_").lower()
    if normalized not in MODEL_ALIASES:
        raise ValueError(f"Unsupported downstream model name: {name}")
    return MODEL_ALIASES[normalized]


def normalize_split_name(name: str) -> str:
    normalized = str(name).strip().replace("-", "_").lower()
    return SPLIT_ALIASES.get(normalized, normalized)


def infer_task_type(y) -> str:
    y_array = np.asarray(y)
    if y_array.ndim == 2 and y_array.shape[1] > 1:
        return "multilabel"
    flat = y_array.ravel()
    flat = flat[~pd.isna(flat)]
    unique = set(np.unique(flat).tolist())
    return "classification" if unique and unique.issubset({0, 1, 0.0, 1.0}) else "regression"


class GAFlagRegistry:
    """Load fold-specific GA flags exported by the public 5.3 notebook."""

    def __init__(self, result_root=None, manifest_csv=None):
        self._flags: dict[tuple[str, str, int, str], str] = {}
        self._flag_spaces: dict[tuple[str, str, int, str], str] = {}
        self._sources: dict[tuple[str, str, int, str], Path] = {}
        # result_root is accepted for compatibility with older notebooks but is
        # intentionally ignored. Public experiments use only the CSV manifest.
        if manifest_csv is None and result_root is not None and str(result_root).lower().endswith(".csv"):
            manifest_csv = result_root
        manifest_path = DEFAULT_GA_FLAG_CSV if manifest_csv is None else Path(manifest_csv)
        self._load_manifest(manifest_path.expanduser().resolve())

    @staticmethod
    def _validate_flag(flag, source) -> str:
        flag = str(flag).strip()
        if not flag or set(flag) - {"0", "1"}:
            raise ValueError(f"Invalid binary GA flag in {source}: {flag!r}")
        if "1" not in flag:
            raise ValueError(f"GA flag selects zero descriptors in {source}")
        return flag

    def _register(self, key, flag, source):
        flag = self._validate_flag(flag, source)
        if len(flag) != 50:
            raise ValueError(
                f"Public GA flags must contain exactly 50 bits in {source}; "
                f"got {len(flag)}"
            )
        if key in self._flags and self._flags[key] != flag:
            raise ValueError(
                f"Conflicting GA flags for {key}: {self._sources[key]} and {source}. "
                "Provide an explicit manifest_csv to choose one."
            )
        self._flags[key] = flag
        self._flag_spaces[key] = "f_regression_k50"
        self._sources[key] = Path(source)

    def _load_manifest(self, path: Path):
        frame = pd.read_csv(path, dtype={"flag": str}).fillna("")
        required = {"dataset", "split_method", "fold", "downstream_model", "flag"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"GA flag manifest is missing columns {sorted(missing)}: {path}")
        for row in frame.to_dict("records"):
            key = (
                str(row["dataset"]),
                normalize_split_name(row["split_method"]),
                int(row["fold"]),
                normalize_model_name(row["downstream_model"]),
            )
            self._register(key, row["flag"], path)

    def get(self, dataset: str, split_method: str, fold: int, downstream_model: str) -> list[bool]:
        flag, _ = self.get_with_space(dataset, split_method, fold, downstream_model)
        return flag

    def get_with_space(
        self, dataset: str, split_method: str, fold: int, downstream_model: str
    ) -> tuple[list[bool], str]:
        key = (
            str(dataset),
            normalize_split_name(split_method),
            int(fold),
            normalize_model_name(downstream_model),
        )
        if key not in self._flags:
            available = [candidate for candidate in self._flags if candidate[0] == dataset]
            raise KeyError(
                f"Missing GA flag for {key}. Available keys for {dataset}: {available}. "
                f"Generate it with the 5.3 notebook and check {DEFAULT_GA_FLAG_CSV}."
            )
        return (
            [character == "1" for character in self._flags[key]],
            self._flag_spaces[key],
        )

    def selected_count(self, dataset, split_method, fold, downstream_model) -> int:
        return int(sum(self.get(dataset, split_method, fold, downstream_model)))

    def missing_keys(
        self, datasets, split_methods, folds, downstream_models,
        n_splits_by_method=None,
    ):
        missing = []
        for dataset in datasets:
            for split_method in split_methods:
                split_method = normalize_split_name(split_method)
                maximum_fold = (
                    n_splits_by_method[split_method]
                    if n_splits_by_method is not None else None
                )
                valid_folds = [
                    int(fold) for fold in folds
                    if maximum_fold is None or int(fold) <= maximum_fold
                ]
                for fold in valid_folds:
                    for model in downstream_models:
                        key = (
                            str(dataset), normalize_split_name(split_method), int(fold),
                            normalize_model_name(model),
                        )
                        if key not in self._flags:
                            missing.append(key)
        return missing

    def to_frame(self) -> pd.DataFrame:
        columns = [
            "dataset", "split_method", "fold", "downstream_model",
            "selected_count", "flag_space", "flag", "source",
        ]
        rows = []
        for key in sorted(self._flags):
            dataset, split_method, fold, model = key
            flag = self._flags[key]
            rows.append({
                "dataset": dataset,
                "split_method": split_method,
                "fold": fold,
                "downstream_model": model,
                "selected_count": flag.count("1"),
                "flag_space": self._flag_spaces[key],
                "flag": flag,
                "source": str(self._sources[key]),
            })
        return pd.DataFrame(rows, columns=columns)


@dataclass
class AblationConfig:
    datasets: Sequence[str] = (
        "ClinTox", "SIDER", "FreeSolv", "ESOL", "Lipo", "Caco2_Wang"
    )
    split_methods: Sequence[str] = ("kfold", "scaffold")
    folds: Sequence[int] = (1, 2, 3, 4, 5)
    downstream_models: Sequence[str] = ("Ridge", "XGBoost", "RF")
    model_params: dict[str, dict] = field(default_factory=dict)
    n_splits: int = 5
    split_n_splits: dict[str, int] = field(default_factory=lambda: {"kfold": 5, "scaffold": 3})
    random_seed: int = 42
    ga_result_root: Path | str = DEFAULT_GA_RESULT_ROOT
    ga_manifest_csv: Path | str | None = DEFAULT_GA_FLAG_CSV
    result_root: Path | str = PROJECT_ROOT / "results" / "ga_ablation"
    missing_flag_policy: str = "error"  # "error" or "skip"
    # Optional explicit control for applying one model-keyed GA subset to
    # multiple downstream models. None preserves strict model-specific lookup.
    shared_flag_source_model: str | None = None
    llm_repo: str = "CohereLabs/aya-expanse-8b"
    llm_family: str = "auto"
    llm_dtype: str = "half"
    llm_device: str = "cuda:0"
    fingerprint_types: Sequence[str] = ("Morgan",)
    fingerprint_n_bits: int = 1024
    # Descriptor-vector ablations can use GA-selected descriptors, full descriptors, or both.
    # Defaults to GA to preserve the original review-control behavior.
    descriptor_vector_scopes: Sequence[str] = ("ga",)
    # normal: raw numerical vector; unit_vector: sklearn Normalizer(l2) per molecule.
    descriptor_vector_scaling_methods: Sequence[str] = ("normal",)
    representation_types: Sequence[str] = ("smiles", "selfies", "iupac")
    # all: keep each representation independently; unresolved IUPAC/SELFIES variants are skipped.
    # raw: compare representations on the identical raw molecule subset where all requested
    #      representations are available.
    representation_compare_mode: str = "all"
    representation_cache_csv: Path | str = (
        PROJECT_ROOT / "results" / "representation_cache.csv"
    )
    prompt_example_root: Path | str = PROJECT_ROOT / "results" / "prompt_examples"
    allow_pubchem_lookup: bool = False
    save_prompt_examples: bool = True

    def __post_init__(self):
        self.downstream_models = tuple(normalize_model_name(name) for name in self.downstream_models)
        self.split_methods = tuple(normalize_split_name(name) for name in self.split_methods)
        self.folds = tuple(int(fold) for fold in self.folds)
        self.descriptor_vector_scopes = tuple(
            str(scope).strip().lower() for scope in self.descriptor_vector_scopes
        )
        invalid_scopes = [
            scope for scope in self.descriptor_vector_scopes if scope not in {"ga", "full"}
        ]
        if invalid_scopes:
            raise ValueError(f"descriptor_vector_scopes must contain only 'ga' or 'full': {invalid_scopes}")
        scaling_aliases = {
            "normal": "normal",
            "none": "normal",
            "raw": "normal",
            "vanilla": "normal",
            "unit": "unit_vector",
            "unitvector": "unit_vector",
            "unit_vector": "unit_vector",
            "normalize": "unit_vector",
            "normalizer": "unit_vector",
        }
        self.descriptor_vector_scaling_methods = tuple(
            scaling_aliases.get(str(method).strip().lower().replace("-", "_").replace(" ", ""), "__invalid__")
            for method in self.descriptor_vector_scaling_methods
        )
        invalid_scaling = [
            method for method in self.descriptor_vector_scaling_methods if method not in {"normal", "unit_vector"}
        ]
        if invalid_scaling:
            raise ValueError(
                "descriptor_vector_scaling_methods must contain only 'normal' or 'unit_vector': "
                f"{invalid_scaling}"
            )
        self.split_n_splits = {
            normalize_split_name(split): int(count)
            for split, count in dict(self.split_n_splits).items()
        }
        self.n_splits_by_method = dict(self.split_n_splits)
        if self.shared_flag_source_model is not None:
            self.shared_flag_source_model = normalize_model_name(
                self.shared_flag_source_model
            )
        self.representation_compare_mode = str(self.representation_compare_mode).strip().lower()
        if self.representation_compare_mode not in {"all", "raw"}:
            raise ValueError("representation_compare_mode must be 'all' or 'raw'")
        if self.missing_flag_policy not in {"error", "skip"}:
            raise ValueError("missing_flag_policy must be 'error' or 'skip'")


@dataclass
class FeatureSelectionConfig(AblationConfig):
    """Configuration for GA-budget-matched feature-selection comparisons."""

    result_root: Path | str = PROJECT_ROOT / "results" / "feature_selection"
    # R3-5 evaluates every selected-descriptor prompt through the same
    # LLM-embedding -> Ridge pipeline used by ChemPrompt.
    downstream_models: Sequence[str] = ("Ridge",)
    feature_selection_methods: Sequence[str] = (
        "lasso", "rfe", "mutual_info", "correlation"
    )
    feature_selection_params: dict[str, dict] = field(default_factory=lambda: {
        "lasso": {},
        "rfe": {},
        "mutual_info": {},
        "correlation": {},
    })


def make_descriptor_engine():
    """Create a descriptor-only LLMModel instance without loading LLM weights."""
    engine = object.__new__(LLMModel)
    engine._descriptor_funcs = OrderedDict()
    engine.property_names = []
    engine.property_funcs = []
    return engine


def reset_and_filter_descriptors(engine, train_smiles):
    engine._descriptor_funcs.clear()
    engine.property_names = []
    engine.property_funcs = []
    engine._filter_descriptors(list(train_smiles))

def _count_if_iterable(value):
    return len(value) if isinstance(value, (list, tuple)) else value


def build_full_descriptor_catalog():
    catalog = OrderedDict()
    for name, function in Descriptors.descList:
        catalog[name] = function
    for name in ("MolLogP", "MolMR"):
        catalog[name] = getattr(Crippen, name)
    for name, function in inspect.getmembers(Lipinski, inspect.isfunction):
        catalog[f"Lipinski_{name}"] = (
            lambda molecule, function=function: _count_if_iterable(function(molecule))
        )
    for name, function in inspect.getmembers(rdMolDescriptors, inspect.isfunction):
        if "fingerprint" in name.lower():
            continue
        if len(inspect.signature(function).parameters) == 1:
            catalog[f"rdMol_{name}"] = function
    for name, function in inspect.getmembers(Fragments, inspect.isfunction):
        catalog[name] = function
    catalog["QED"] = QED.qed
    return catalog


def configure_forced_descriptor_pool(engine, pool_names, catalog):
    missing = [name for name in pool_names if name not in catalog]
    if missing:
        raise KeyError(f"Missing descriptors in full RDKit catalog: {missing}")
    engine._descriptor_funcs = OrderedDict((name, catalog[name]) for name in pool_names)
    engine.property_names = [name.replace("_", " ") for name in pool_names]
    engine.property_funcs = [
        (lambda molecule, function=function: function(molecule))
        for function in engine._descriptor_funcs.values()
    ]


def _raw_descriptor_frame(engine, smiles: Sequence[str]) -> pd.DataFrame:
    rows = []
    all_flag = [True] * len(engine.property_names)
    for smi in smiles:
        rows.append(engine._calculate_properties(str(smi), all_flag))
    return pd.DataFrame(rows, columns=engine.property_names).replace([np.inf, -np.inf], np.nan)


def descriptor_train_test_frames(engine, train_smiles, test_smiles):
    train_frame = _raw_descriptor_frame(engine, train_smiles)
    test_frame = _raw_descriptor_frame(engine, test_smiles)
    train_medians = train_frame.median(axis=0).fillna(0.0)
    train_frame = train_frame.fillna(train_medians).fillna(0.0)
    test_frame = test_frame.fillna(train_medians).fillna(0.0)
    return train_frame, test_frame


def _save_split_csvs(frame: pd.DataFrame, run_root: Path, stem: str) -> None:
    """Save one additional CSV per split without removing the combined CSV."""
    if frame.empty or "split_method" not in frame.columns:
        return
    for split_method, split_frame in frame.groupby("split_method", dropna=False):
        split_name = normalize_split_name(split_method)
        split_frame.to_csv(run_root / f"{stem}_{split_name}.csv", index=False)


def validate_flag(flag, descriptor_names, key):
    if len(flag) != len(descriptor_names):
        raise ValueError(
            f"GA flag length mismatch for {key}: flag={len(flag)}, "
            f"filtered descriptors={len(descriptor_names)}. The same duplicate-retaining "
            "descriptor code and outer split must be used as in 5.3."
        )
    if not any(flag):
        raise ValueError(f"GA flag selects no descriptors for {key}")


def _format_descriptor_parts(names, values):
    parts = []
    for name, value in zip(names, values):
        if pd.isna(value):
            continue
        if isinstance(value, (float, np.floating, int, np.integer)):
            parts.append(f"{name}: {float(value):.5f}")
        else:
            parts.append(f"{name}: {value}")
    return parts


def build_prompt(representation_label, representation, names, values, descriptor_only=False):
    descriptor_text = " | ".join(_format_descriptor_parts(names, values))
    if descriptor_only:
        return f"Descriptors: {descriptor_text}" if descriptor_text else "Descriptors: none"
    prefix = f"{representation_label.upper()}: {representation}"
    return f"{prefix} | {descriptor_text}" if descriptor_text else prefix


def embed_prompts(llm, prompts: Sequence[str], description: str) -> np.ndarray:
    vectors = [llm._embed_prompt(prompt) for prompt in tqdm(prompts, desc=description)]
    return np.asarray(vectors)


def stable_shuffled_names(names: Sequence[str], key, random_seed=42) -> list[str]:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).digest()
    derived_seed = (int.from_bytes(digest[:4], "little") + int(random_seed)) % (2**32)
    rng = np.random.RandomState(derived_seed)
    shuffled = list(names)
    rng.shuffle(shuffled)
    if len(shuffled) > 1 and shuffled == list(names):
        shuffled = shuffled[1:] + shuffled[:1]
    return shuffled


RANDOM_WORD_FALLBACK_BANK = (
    "amber", "anchor", "apple", "arrow", "atlas", "aurora", "bamboo", "beacon",
    "breeze", "bridge", "canvas", "canyon", "cedar", "cinder", "circle", "cloud",
    "cobalt", "comet", "copper", "coral", "crystal", "delta", "ember", "falcon",
    "forest", "galaxy", "harbor", "hazel", "island", "jasmine", "lantern",
    "lotus", "magnet", "marble", "meadow", "meteor", "nebula", "onyx",
    "orchid", "pebble", "phoenix", "planet", "quartz", "raven", "river",
    "saffron", "shadow", "silver", "summit", "temple", "thunder", "tundra",
    "velvet", "violet", "willow", "zephyr",
)


def stable_random_word_names(names: Sequence[str], key, random_seed=42) -> list[str]:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).digest()
    derived_seed = (int.from_bytes(digest[:4], "little") + int(random_seed)) % (2**32)
    rng = np.random.RandomState(derived_seed)
    words: list[str] = []

    try:
        from random_word import RandomWords
        generator = RandomWords()
        for _ in range(len(names) * 4):
            word = generator.get_random_word()
            if word:
                clean = re.sub(r"[^A-Za-z0-9]+", "_", str(word)).strip("_").lower()
                if clean and clean not in words:
                    words.append(clean)
            if len(words) >= len(names):
                break
    except Exception:
        words = []

    if len(words) < len(names):
        bank = list(RANDOM_WORD_FALLBACK_BANK)
        rng.shuffle(bank)
        for word in bank:
            if word not in words:
                words.append(word)
            if len(words) >= len(names):
                break

    while len(words) < len(names):
        words.append(f"random_word_{len(words) + 1}")
    return words[:len(names)]


class RepresentationResolver:
    """Resolve SMILES/SELFIES/IUPAC/InChI with a persistent, user-inspectable CSV cache.

    Cache keys include dataset + SMILES so representation strings from different
    datasets never overwrite one another.
    """

    CACHE_COLUMNS = ["dataset", "smiles", "selfies", "iupac", "inchi"]

    def __init__(self, cache_csv, allow_pubchem_lookup=False):
        self.cache_csv = Path(cache_csv)
        self.allow_pubchem_lookup = allow_pubchem_lookup
        if self.cache_csv.exists():
            frame = pd.read_csv(self.cache_csv).fillna("")
            if "dataset" not in frame.columns:
                frame["dataset"] = ""
            for column in self.CACHE_COLUMNS:
                if column not in frame.columns:
                    frame[column] = ""
        else:
            frame = pd.DataFrame(columns=self.CACHE_COLUMNS)
        self.records = {}
        for row in frame.to_dict("records"):
            dataset = str(row.get("dataset", ""))
            smiles = str(row["smiles"])
            self.records[(dataset, smiles)] = {
                "selfies": str(row.get("selfies", "")),
                "iupac": str(row.get("iupac", "")),
                "inchi": str(row.get("inchi", "")),
            }

    def _save(self):
        self.cache_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"dataset": dataset, "smiles": smiles, **values}
            for (dataset, smiles), values in sorted(self.records.items())
        ]
        pd.DataFrame(rows, columns=self.CACHE_COLUMNS).to_csv(
            self.cache_csv, index=False
        )

    def _selfies(self, smiles):
        try:
            import selfies
        except ImportError as exc:
            raise ImportError(
                "SELFIES comparison requires the 'selfies' package or pre-populated "
                f"values in {self.cache_csv}."
            ) from exc
        try:
            return selfies.encoder(smiles)
        except Exception:
            # Some benchmark SMILES, e.g. aromatic nitro forms, violate the
            # package's strict semantic constraints although RDKit accepts them.
            # For this ablation we need a deterministic text representation for
            # every molecule, so retry with SELFIES semantic checking relaxed.
            return selfies.encoder(smiles, strict=False)

    @staticmethod
    def _canonical_smiles(smiles):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return str(smiles)
        return Chem.MolToSmiles(molecule, canonical=True)

    @classmethod
    def _pubchem_iupac(cls, smiles):
        query_smiles = cls._canonical_smiles(smiles)
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/"
            f"{quote(query_smiles, safe='')}/property/IUPACName/JSON"
        )
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        properties = response.json()["PropertyTable"]["Properties"]
        if not properties or not properties[0].get("IUPACName"):
            raise ValueError(f"PubChem returned no IUPAC name for {smiles}")
        return properties[0]["IUPACName"]

    @staticmethod
    def _inchi(smiles):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            raise ValueError(f"RDKit failed to parse SMILES for InChI conversion: {smiles}")
        return Chem.MolToInchi(molecule)

    def resolve(self, smiles: str, representation_type: str, dataset: str = "") -> str:
        representation_type = representation_type.lower()
        smiles = str(smiles)
        dataset = str(dataset or "")
        if representation_type == "smiles":
            return smiles
        if representation_type not in {"selfies", "iupac", "inchi"}:
            raise ValueError(f"Unsupported representation type: {representation_type}")
        record = self.records.setdefault((dataset, smiles), {"selfies": "", "iupac": "", "inchi": ""})
        if not record.get(representation_type):
            unscoped_record = self.records.get(("", smiles), {})
            unscoped_value = unscoped_record.get(representation_type, "")
            if unscoped_value:
                record[representation_type] = unscoped_value
                self._save()
        if record[representation_type]:
            return record[representation_type]
        if representation_type == "selfies":
            value = self._selfies(smiles)
        elif representation_type == "inchi":
            value = self._inchi(smiles)
        elif self.allow_pubchem_lookup:
            value = self._pubchem_iupac(smiles)
        else:
            raise KeyError(
                f"Missing cached IUPAC name for dataset={dataset}, smiles={smiles}. "
                f"Populate {self.cache_csv} or set allow_pubchem_lookup=True."
            )
        record[representation_type] = value
        self._save()
        return value


def _resolve_representations_or_failures(
    resolver: RepresentationResolver,
    smiles_values: Sequence[str],
    dataset_indices: Sequence[int],
    representation_type: str,
    dataset: str,
    split_method: str,
    fold: int,
    downstream_model: str,
    subset: str,
) -> tuple[list[str], list[dict]]:
    resolved, failures = [], []
    for dataset_index, smiles in zip(dataset_indices, smiles_values):
        try:
            resolved.append(resolver.resolve(str(smiles), representation_type, dataset=dataset))
        except Exception as exc:
            failures.append({
                "dataset": dataset,
                "split_method": split_method,
                "fold": int(fold),
                "downstream_model": downstream_model,
                "subset": subset,
                "dataset_index": int(dataset_index),
                "smiles": str(smiles),
                "representation_type": representation_type,
                "reason": str(exc),
            })
    return resolved, failures


def _make_llm(config: AblationConfig):
    return LLMModel(
        model_repo=config.llm_repo,
        dtype=config.llm_dtype,
        device=config.llm_device,
        model_family=config.llm_family,
    )


def _release_llm(llm):
    if llm is None:
        return
    try:
        llm.model.to("cpu")
    except Exception:
        pass
    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _evaluate(model_name, task_type, train_x, y_train, test_x, y_test, test_smiles, save_dir, config):
    model_class = MODEL_CLASSES[model_name]
    model = model_class(
        model_type=task_type,
        save_dir=str(save_dir),
        split_method="external",
        random_seed=config.random_seed,
        **config.model_params.get(model_name, {}),
    )
    metrics = model.fit_and_evaluate(
        data_list=list(test_smiles),
        train_x=np.asarray(train_x),
        train_y=y_train,
        test_x=np.asarray(test_x),
        test_y=y_test,
    )
    # RMSE is always reported on the test-set z-score scale.
    if "rmse" in metrics:
        y_true_for_rmse = np.asarray(y_test, dtype=float).ravel()
        y_pred_for_rmse = np.asarray(model.model.predict(np.asarray(test_x)), dtype=float).ravel()
        valid_rmse = ~(np.isnan(y_true_for_rmse) | np.isnan(y_pred_for_rmse))
        test_std = float(np.nanstd(y_true_for_rmse[valid_rmse]))
        if test_std <= 0:
            raise ValueError(
                f"{save_dir}: test-set standard deviation is zero; cannot compute z-score RMSE."
            )
        metrics["rmse"] = [
            float(
                np.sqrt(
                    np.nanmean(
                        (y_true_for_rmse[valid_rmse] - y_pred_for_rmse[valid_rmse]) ** 2
                    )
                )
                / test_std
            )
        ]
    return {name: float(np.nanmean(values)) for name, values in metrics.items()}


def _split_iterator(smiles, y, split_method, config):
    split_method = normalize_split_name(split_method)
    n_splits = getattr(config, "split_n_splits", {}).get(split_method, config.n_splits)
    split_input = smiles if split_method == "scaffold" else np.arange(len(smiles))
    splitter = DataSplitter(
        split_input, y, num_folds=n_splits, random_seed=config.random_seed
    )
    yield from splitter.get_split_indices(split_method=split_method, task_type=infer_task_type(y))


def _valid_folds_for_split(split_method, config):
    split_method = normalize_split_name(split_method)
    n_splits = getattr(config, "split_n_splits", {}).get(split_method, config.n_splits)
    return tuple(fold for fold in config.folds if int(fold) <= int(n_splits))


def _selected_prompt_embeddings(
    llm, train_frame, test_frame, flag, mode, key, config, representation_type=None,
    resolver=None, train_representations=None, test_representations=None, dataset_name="",
    fixed_value_frame=None,
):
    selected_names = train_frame.columns[np.asarray(flag, dtype=bool)].tolist()
    train_values = train_frame.loc[:, selected_names].to_numpy()
    test_values = test_frame.loc[:, selected_names].to_numpy()
    if mode == "shuffled_descriptor_names":
        display_names = stable_shuffled_names(selected_names, key, config.random_seed)
    elif mode in {"random_word", "fixed_random_word_names_values"}:
        display_names = stable_random_word_names(selected_names, key, config.random_seed)
    else:
        display_names = selected_names

    if mode == "shuffled_descriptor_values":
        value_source_names = stable_shuffled_names(selected_names, key, config.random_seed)
        train_values = train_frame.loc[:, value_source_names].to_numpy()
        test_values = test_frame.loc[:, value_source_names].to_numpy()
    else:
        value_source_names = selected_names

    if mode in {"fixed_descriptor_names_values", "fixed_random_word_names_values"}:
        if fixed_value_frame is None:
            raise ValueError(f"{mode} requires fixed_value_frame.")
        fixed_values = fixed_value_frame.loc[:, selected_names].to_numpy()
        if fixed_values.shape[0] != 1:
            raise ValueError(f"{mode} expects exactly one fixed descriptor row, got {fixed_values.shape[0]}.")
        train_values = np.repeat(fixed_values, repeats=len(train_values), axis=0)
        test_values = np.repeat(fixed_values, repeats=len(test_values), axis=0)

    if mode == "descriptor_only_embedding":
        train_prompts = [build_prompt(None, None, display_names, row, descriptor_only=True) for row in train_values]
        test_prompts = [build_prompt(None, None, display_names, row, descriptor_only=True) for row in test_values]
    else:
        train_smiles, test_smiles = key[-2], key[-1]
        representation_type = representation_type or "smiles"
        if train_representations is None or test_representations is None:
            if resolver is None:
                train_representations, test_representations = train_smiles, test_smiles
            else:
                train_representations = [resolver.resolve(smi, representation_type, dataset=dataset_name) for smi in train_smiles]
                test_representations = [resolver.resolve(smi, representation_type, dataset=dataset_name) for smi in test_smiles]
        train_prompts = [
            build_prompt(representation_type, rep, display_names, row)
            for rep, row in zip(train_representations, train_values)
        ]
        test_prompts = [
            build_prompt(representation_type, rep, display_names, row)
            for rep, row in zip(test_representations, test_values)
        ]
    return (
        embed_prompts(llm, train_prompts, f"train {mode}"),
        embed_prompts(llm, test_prompts, f"test {mode}"),
        train_prompts[0] if train_prompts else "",
        selected_names,
        display_names,
        value_source_names,
    )




def _prepare_aligned_representations(
    resolver: RepresentationResolver,
    representation_types: Sequence[str],
    dataset: str,
    split_method: str,
    fold: int,
    downstream_model: str,
    train_smiles: Sequence[str],
    test_smiles: Sequence[str],
    train_dataset_indices: Sequence[int],
    test_dataset_indices: Sequence[int],
) -> tuple[set[int], set[int], list[dict]]:
    """Find rows that cannot support every requested non-SMILES representation."""
    failed_train_indices: set[int] = set()
    failed_test_indices: set[int] = set()
    failures: list[dict] = []
    for representation_type in representation_types:
        if str(representation_type).lower() == "smiles":
            continue
        _, train_failures = _resolve_representations_or_failures(
            resolver, train_smiles, train_dataset_indices,
            representation_type, dataset, split_method, fold,
            downstream_model, "train",
        )
        _, test_failures = _resolve_representations_or_failures(
            resolver, test_smiles, test_dataset_indices,
            representation_type, dataset, split_method, fold,
            downstream_model, "test",
        )
        failures.extend(train_failures + test_failures)
        failed_train_indices.update(int(row["dataset_index"]) for row in train_failures)
        failed_test_indices.update(int(row["dataset_index"]) for row in test_failures)
    return failed_train_indices, failed_test_indices, failures


def _append_dataset_prompt_examples(
    config: AblationConfig,
    mode: str,
    dataset: str,
    split_method: str,
    fold: int,
    downstream_model: str,
    variant: str,
    example_text: str,
    max_examples: int = 5,
) -> None:
    if not config.save_prompt_examples or not example_text:
        return
    out_dir = Path(config.prompt_example_root) / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset}.txt"
    existing = out_path.read_text(encoding="utf-8") if out_path.exists() else ""
    if existing.count("[PROMPT_EXAMPLE") >= max_examples:
        return
    next_id = existing.count("[PROMPT_EXAMPLE") + 1
    block = (
        f"\n[PROMPT_EXAMPLE {next_id}]\n"
        f"dataset: {dataset}\n"
        f"split_method: {split_method}\n"
        f"fold: {fold}\n"
        f"downstream_model: {downstream_model}\n"
        f"variant: {variant}\n"
        f"prompt:\n{example_text}\n"
    )
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(block.lstrip("\n") if not existing else block)


def run_ablation(mode: str, config: AblationConfig | None = None) -> pd.DataFrame:
    """Run one ablation across dataset → split → fold → downstream model."""
    if mode not in EXPERIMENT_MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {sorted(EXPERIMENT_MODES)}")
    config = config or AblationConfig()
    # The descriptor-only text control intentionally uses the complete filtered
    # duplicate-retaining descriptor set. Every other GA ablation still resolves its
    # fold/model-specific subset through GAFlagRegistry.
    uses_ga_flags = mode != "descriptor_only_embedding"
    registry = (
        GAFlagRegistry(config.ga_result_root, config.ga_manifest_csv)
        if uses_ga_flags
        else None
    )
    run_id = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S_%f")
    run_root = Path(config.result_root) / mode / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    if registry is not None:
        registry.to_frame().to_csv(run_root / "ga_flag_inventory.csv", index=False)

        required_flag_models = (
            [config.shared_flag_source_model]
            if config.shared_flag_source_model is not None
            else config.downstream_models
        )
        missing_keys = []
        for split_method in config.split_methods:
            missing_keys.extend(
                registry.missing_keys(
                    config.datasets,
                    [split_method],
                    _valid_folds_for_split(split_method, config),
                    required_flag_models,
                )
            )
        if missing_keys and config.missing_flag_policy == "error":
            preview = "\n".join(map(str, missing_keys[:20]))
            remainder = len(missing_keys) - min(len(missing_keys), 20)
            suffix = f"\n... and {remainder} more" if remainder else ""
            raise KeyError(
                f"Missing {len(missing_keys)} required GA flag combinations:\n{preview}{suffix}\n"
                "Complete the corresponding 5.3 runs or provide ga_manifest_csv."
            )

    rows, skipped_rows, skipped_representation_rows = [], [], []
    representation_count_rows = []
    descriptor_catalog = build_full_descriptor_catalog()
    resolver = None
    if mode == "representation_prompt":
        resolver = RepresentationResolver(
            config.representation_cache_csv, config.allow_pubchem_lookup
        )

    for dataset in config.datasets:
        smiles, y = DataLoader().load_dataset(dataset)
        smiles, y = np.asarray(smiles), np.asarray(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        task_type = infer_task_type(y)
        needs_llm = mode not in {"ga_descriptor_ml", "fingerprint_descriptor"}
        llm = _make_llm(config) if needs_llm else make_descriptor_engine()
        try:
            # Build the same filtered duplicate-retaining descriptor universe/order
            # used by full_descriptors_embedding.py. GA modes
            # apply a fold-specific full_flag; descriptor-only text keeps all
            # descriptors in this universe. Model fitting uses outer-train only.
            reset_and_filter_descriptors(llm, smiles.tolist())
            for split_method in config.split_methods:
                for fold, (train_idx, test_idx) in enumerate(
                    _split_iterator(smiles, y, split_method, config), start=1
                ):
                    if fold not in config.folds:
                        continue
                    train_smiles = smiles[train_idx].tolist()
                    test_smiles = smiles[test_idx].tolist()
                    train_dataset_indices = np.asarray(train_idx, dtype=int).tolist()
                    test_dataset_indices = np.asarray(test_idx, dtype=int).tolist()
                    y_train, y_test = y[train_idx], y[test_idx]
                    train_frame, test_frame = descriptor_train_test_frames(
                        llm, train_smiles, test_smiles
                    )

                    for model_name in config.downstream_models:
                        active_train_frame, active_test_frame = train_frame, test_frame
                        lookup_key = (dataset, split_method, fold, model_name)
                        flag_lookup_key = lookup_key
                        candidate_selection_rows = None
                        if registry is None:
                            flag = [True] * len(llm.property_names)
                            descriptor_scope = "full_with_duplicates"
                            flag_filename = "full_with_duplicates_flag.txt"
                        else:
                            try:
                                if config.shared_flag_source_model is not None:
                                    flag_lookup_key = (
                                        dataset, split_method, fold,
                                        config.shared_flag_source_model,
                                    )
                                source_flag, flag_space = registry.get_with_space(
                                    *flag_lookup_key
                                )
                                if flag_space != "f_regression_k50":
                                    raise ValueError(
                                        f"Public GA flags must use f_regression_k50; got {flag_space!r}"
                                    )
                                if len(source_flag) != 50:
                                    raise ValueError(
                                        f"f_regression_k50 flag must contain 50 bits for "
                                        f"{lookup_key}; got {len(source_flag)}"
                                    )
                                selection_values = llm.get_descriptor_values(train_smiles)
                                selection_frame = pd.DataFrame(
                                    selection_values, columns=llm.property_names
                                )
                                selector = descriptor_selection().fit_feature_selector(
                                    selection_frame, y_train, k=50, method="f_regression"
                                )
                                selected_indices = selector.selected_indices
                                if len(selected_indices) != len(source_flag):
                                    raise ValueError(
                                        f"Candidate count {len(selected_indices)} != flag "
                                        f"length {len(source_flag)} for {lookup_key}"
                                    )
                                flag = [False] * len(llm.property_names)
                                candidate_selection_rows = []
                                for position, (keep, descriptor_index) in enumerate(
                                    zip(source_flag, selected_indices)
                                ):
                                    descriptor_index = int(descriptor_index)
                                    flag[descriptor_index] = bool(keep)
                                    candidate_selection_rows.append({
                                        "candidate_position": position,
                                        "descriptor_index": descriptor_index,
                                        "descriptor_name": llm.property_names[descriptor_index],
                                        "ga_selected": bool(keep),
                                    })
                                validate_flag(flag, active_train_frame.columns, lookup_key)
                            except (KeyError, ValueError) as exc:
                                skipped_rows.append({
                                    "dataset": dataset,
                                    "split_method": split_method,
                                    "fold": fold,
                                    "downstream_model": model_name,
                                    "reason": str(exc),
                                })
                                pd.DataFrame(skipped_rows).to_csv(run_root / "missing_or_invalid_flags.csv", index=False)
                                if config.missing_flag_policy == "error":
                                    raise
                                print(f"[SKIP] {exc}")
                                continue
                            descriptor_scope = "ga_selected_f_regression_k50"
                            flag_filename = "ga_full_flag.txt"

                        base_dir = run_root / dataset / split_method / f"fold_{fold}" / model_name
                        base_dir.mkdir(parents=True, exist_ok=True)
                        (base_dir / flag_filename).write_text(
                            "".join("1" if keep else "0" for keep in flag), encoding="utf-8"
                        )
                        if candidate_selection_rows is not None:
                            candidate_flag_name = "ga_candidate_flag_50.txt"
                            candidate_csv_name = "f_regression_candidates_and_ga_selection.csv"
                            (base_dir / candidate_flag_name).write_text(
                                "".join("1" if keep else "0" for keep in source_flag),
                                encoding="utf-8",
                            )
                            pd.DataFrame(candidate_selection_rows).to_csv(
                                base_dir / candidate_csv_name,
                                index=False,
                            )
                        selected_names = active_train_frame.columns[np.asarray(flag, dtype=bool)].tolist()
                        common = {
                            "run_id": run_id,
                            "experiment": mode,
                            "dataset": dataset,
                            "split_method": split_method,
                            "fold": fold,
                            "task_type": task_type,
                            "downstream_model": model_name,
                            "ga_flag_source_model": (
                                flag_lookup_key[3] if registry is not None else "none"
                            ),
                            "descriptor_scope": descriptor_scope,
                            "regression_metric_scale": (
                                "test_zscore" if task_type == "regression" else "none"
                            ),
                            "selected_descriptor_count": len(selected_names),
                        }
                        eval_train_smiles = list(train_smiles)
                        eval_test_smiles = list(test_smiles)
                        eval_train_indices = list(train_dataset_indices)
                        eval_test_indices = list(test_dataset_indices)
                        eval_y_train = y_train
                        eval_y_test = y_test
                        eval_train_frame = active_train_frame
                        eval_test_frame = active_test_frame

                        variants: list[tuple[str, np.ndarray, np.ndarray, dict, str]] = []
                        if mode == "ga_descriptor_ml":
                            for descriptor_vector_scope in config.descriptor_vector_scopes:
                                vector_names = (
                                    selected_names
                                    if descriptor_vector_scope == "ga"
                                    else active_train_frame.columns.tolist()
                                )
                                base_train_x = active_train_frame.loc[:, vector_names].to_numpy()
                                base_test_x = active_test_frame.loc[:, vector_names].to_numpy()
                                for scaling_method in config.descriptor_vector_scaling_methods:
                                    if scaling_method == "unit_vector":
                                        scaler = Normalizer(norm="l2")
                                        train_x = scaler.transform(base_train_x)
                                        test_x = scaler.transform(base_test_x)
                                        scaler_label = "Normalizer(l2)"
                                    else:
                                        train_x = base_train_x
                                        test_x = base_test_x
                                        scaler_label = "normal"
                                    variants.append((
                                        f"rdkit_descriptor_vector_{descriptor_vector_scope}_{scaling_method}",
                                        train_x,
                                        test_x,
                                        {
                                            "descriptor_vector_scope": descriptor_vector_scope,
                                            "descriptor_vector_scaling_method": scaling_method,
                                            "descriptor_scope": (
                                                descriptor_scope
                                                if descriptor_vector_scope == "ga"
                                                else "full_with_duplicates"
                                            ),
                                            "feature_scaler": scaler_label,
                                            "selected_descriptor_count": len(vector_names),
                                            "variant_descriptor_names": vector_names,
                                        },
                                        "",
                                    ))
                        elif mode == "fingerprint_descriptor":
                            for descriptor_vector_scope in config.descriptor_vector_scopes:
                                vector_names = (
                                    selected_names
                                    if descriptor_vector_scope == "ga"
                                    else active_train_frame.columns.tolist()
                                )
                                train_descriptors = active_train_frame.loc[:, vector_names].to_numpy()
                                test_descriptors = active_test_frame.loc[:, vector_names].to_numpy()
                                for fp_type in config.fingerprint_types:
                                    generator = FingerprintGenerator(
                                        fp_type=fp_type, n_bits=config.fingerprint_n_bits
                                    )
                                    train_fp = generator.transform(train_smiles)
                                    test_fp = generator.transform(test_smiles)
                                    combined_train = np.concatenate(
                                        [train_fp, train_descriptors], axis=1
                                    )
                                    combined_test = np.concatenate(
                                        [test_fp, test_descriptors], axis=1
                                    )
                                    # Fit preprocessing only on the outer-training fold.
                                    # Scaling is important for Ridge/logistic models and is
                                    # harmless when a tree model is selected for extension.
                                    scaler = StandardScaler()
                                    combined_train = scaler.fit_transform(combined_train)
                                    combined_test = scaler.transform(combined_test)
                                    variants.append((
                                        f"{fp_type}_{descriptor_vector_scope}",
                                        combined_train,
                                        combined_test,
                                        {
                                            "llm_used": False,
                                            "projection_used": False,
                                            "feature_scaler": "StandardScaler(train_only)",
                                            "fingerprint_dimension": int(train_fp.shape[1]),
                                            "descriptor_dimension": int(train_descriptors.shape[1]),
                                            "descriptor_vector_scope": descriptor_vector_scope,
                                            "descriptor_scope": (
                                                descriptor_scope
                                                if descriptor_vector_scope == "ga"
                                                else "full_with_duplicates"
                                            ),
                                            "selected_descriptor_count": len(vector_names),
                                            "variant_descriptor_names": vector_names,
                                        },
                                        "",
                                    ))
                        elif mode == "representation_prompt":
                            if config.representation_compare_mode == "raw" and resolver is not None:
                                failed_train, failed_test, representation_failures = (
                                    _prepare_aligned_representations(
                                        resolver, config.representation_types, dataset, split_method,
                                        fold, model_name, train_smiles, test_smiles,
                                        train_dataset_indices, test_dataset_indices,
                                    )
                                )
                                if representation_failures:
                                    skipped_representation_rows.extend(representation_failures)
                                    pd.DataFrame(skipped_representation_rows).drop_duplicates(
                                        subset=[
                                            "dataset", "split_method", "fold", "downstream_model",
                                            "subset", "dataset_index", "smiles", "representation_type",
                                        ]
                                    ).to_csv(run_root / "skipped_representations.csv", index=False)
                                train_keep_mask = np.asarray([
                                    int(index) not in failed_train for index in train_dataset_indices
                                ], dtype=bool)
                                test_keep_mask = np.asarray([
                                    int(index) not in failed_test for index in test_dataset_indices
                                ], dtype=bool)
                                if not train_keep_mask.any() or not test_keep_mask.any():
                                    reason = (
                                        f"representation_compare_mode=raw left "
                                        f"train={int(train_keep_mask.sum())}, "
                                        f"test={int(test_keep_mask.sum())} usable molecules"
                                    )
                                    skipped_rows.append({
                                        "dataset": dataset,
                                        "split_method": split_method,
                                        "fold": fold,
                                        "downstream_model": model_name,
                                        "reason": reason,
                                    })
                                    pd.DataFrame(skipped_rows).to_csv(
                                        run_root / "missing_or_invalid_flags.csv", index=False
                                    )
                                    print(f"[SKIP] {dataset} {split_method} fold {fold} {model_name}: {reason}")
                                    continue
                                eval_train_smiles = [
                                    smi for smi, keep in zip(train_smiles, train_keep_mask) if keep
                                ]
                                eval_test_smiles = [
                                    smi for smi, keep in zip(test_smiles, test_keep_mask) if keep
                                ]
                                eval_train_indices = [
                                    int(index) for index, keep in zip(train_dataset_indices, train_keep_mask) if keep
                                ]
                                eval_test_indices = [
                                    int(index) for index, keep in zip(test_dataset_indices, test_keep_mask) if keep
                                ]
                                eval_y_train = y_train[train_keep_mask]
                                eval_y_test = y_test[test_keep_mask]
                                eval_train_frame = active_train_frame.iloc[train_keep_mask].reset_index(drop=True)
                                eval_test_frame = active_test_frame.iloc[test_keep_mask].reset_index(drop=True)
                                common["representation_compare_mode"] = "raw"
                                common["train_raw_count"] = int(len(train_smiles))
                                common["test_raw_count"] = int(len(test_smiles))
                                common["train_aligned_count"] = int(len(eval_train_smiles))
                                common["test_aligned_count"] = int(len(eval_test_smiles))
                                pd.DataFrame([
                                    {
                                        "dataset": dataset,
                                        "split_method": split_method,
                                        "fold": fold,
                                        "downstream_model": model_name,
                                        "subset": "train",
                                        "dataset_index": index,
                                        "smiles": smi,
                                        "used_for_aligned_comparison": True,
                                    }
                                    for index, smi in zip(eval_train_indices, eval_train_smiles)
                                ] + [
                                    {
                                        "dataset": dataset,
                                        "split_method": split_method,
                                        "fold": fold,
                                        "downstream_model": model_name,
                                        "subset": "test",
                                        "dataset_index": index,
                                        "smiles": smi,
                                        "used_for_aligned_comparison": True,
                                    }
                                    for index, smi in zip(eval_test_indices, eval_test_smiles)
                                ]).to_csv(base_dir / "aligned_representation_subset.csv", index=False)
                            elif config.representation_compare_mode == "all":
                                common["representation_compare_mode"] = "all"

                            for representation_type in config.representation_types:
                                rep_train_smiles = list(eval_train_smiles)
                                rep_test_smiles = list(eval_test_smiles)
                                rep_train_indices = list(eval_train_indices)
                                rep_test_indices = list(eval_test_indices)
                                rep_y_train = eval_y_train
                                rep_y_test = eval_y_test
                                rep_train_frame = eval_train_frame
                                rep_test_frame = eval_test_frame
                                resolved_train_representations = None
                                resolved_test_representations = None
                                train_failures, test_failures = [], []

                                if resolver is not None and representation_type != "smiles":
                                    resolved_train_all, train_failures = (
                                        _resolve_representations_or_failures(
                                            resolver, eval_train_smiles, eval_train_indices,
                                            representation_type, dataset, split_method, fold,
                                            model_name, "train",
                                        )
                                    )
                                    resolved_test_all, test_failures = (
                                        _resolve_representations_or_failures(
                                            resolver, eval_test_smiles, eval_test_indices,
                                            representation_type, dataset, split_method, fold,
                                            model_name, "test",
                                        )
                                    )
                                    representation_failures = train_failures + test_failures
                                    failed_train = {int(row["dataset_index"]) for row in train_failures}
                                    failed_test = {int(row["dataset_index"]) for row in test_failures}
                                    if representation_failures:
                                        skipped_representation_rows.extend(representation_failures)
                                        pd.DataFrame(skipped_representation_rows).drop_duplicates(
                                            subset=[
                                                "dataset", "split_method", "fold", "downstream_model",
                                                "subset", "dataset_index", "smiles", "representation_type",
                                            ]
                                        ).to_csv(run_root / "skipped_representations.csv", index=False)
                                    train_keep_mask = np.asarray([
                                        int(index) not in failed_train for index in eval_train_indices
                                    ], dtype=bool)
                                    test_keep_mask = np.asarray([
                                        int(index) not in failed_test for index in eval_test_indices
                                    ], dtype=bool)
                                    if not train_keep_mask.any() or not test_keep_mask.any():
                                        reason = (
                                            f"representation={representation_type} left "
                                            f"train={int(train_keep_mask.sum())}, "
                                            f"test={int(test_keep_mask.sum())} usable molecules"
                                        )
                                        skipped_rows.append({
                                            "dataset": dataset,
                                            "split_method": split_method,
                                            "fold": fold,
                                            "downstream_model": model_name,
                                            "reason": reason,
                                        })
                                        pd.DataFrame(skipped_rows).to_csv(run_root / "missing_or_invalid_flags.csv", index=False)
                                        print(f"[SKIP] {dataset} {split_method} fold {fold} {model_name}: {reason}")
                                        continue
                                    rep_train_smiles = [
                                        smi for smi, keep in zip(eval_train_smiles, train_keep_mask) if keep
                                    ]
                                    rep_test_smiles = [
                                        smi for smi, keep in zip(eval_test_smiles, test_keep_mask) if keep
                                    ]
                                    rep_train_indices = [
                                        int(index) for index, keep in zip(eval_train_indices, train_keep_mask) if keep
                                    ]
                                    rep_test_indices = [
                                        int(index) for index, keep in zip(eval_test_indices, test_keep_mask) if keep
                                    ]
                                    rep_y_train = eval_y_train[train_keep_mask]
                                    rep_y_test = eval_y_test[test_keep_mask]
                                    rep_train_frame = eval_train_frame.iloc[train_keep_mask].reset_index(drop=True)
                                    rep_test_frame = eval_test_frame.iloc[test_keep_mask].reset_index(drop=True)
                                    resolved_train_representations = list(resolved_train_all)
                                    resolved_test_representations = list(resolved_test_all)

                                representation_count_rows.append({
                                    "dataset": dataset,
                                    "split_method": split_method,
                                    "fold": fold,
                                    "downstream_model": model_name,
                                    "representation_type": representation_type,
                                    "raw_train_count": int(len(eval_train_smiles)),
                                    "raw_test_count": int(len(eval_test_smiles)),
                                    "missing_train_count": int(len(train_failures)),
                                    "missing_test_count": int(len(test_failures)),
                                    "used_train_count": int(len(rep_train_smiles)),
                                    "used_test_count": int(len(rep_test_smiles)),
                                })
                                pd.DataFrame(representation_count_rows).to_csv(
                                    run_root / "representation_missing_counts.csv", index=False
                                )
                                prompt_key = lookup_key + (rep_train_smiles, rep_test_smiles)
                                train_x, test_x, example, _, _, _ = _selected_prompt_embeddings(
                                    llm, rep_train_frame, rep_test_frame, flag, mode, prompt_key, config,
                                    representation_type=representation_type, resolver=resolver,
                                    train_representations=resolved_train_representations,
                                    test_representations=resolved_test_representations,
                                    dataset_name=dataset,
                                )
                                metadata = {
                                    "raw_train_count": int(len(eval_train_smiles)),
                                    "raw_test_count": int(len(eval_test_smiles)),
                                    "missing_train_count": int(len(train_failures)),
                                    "missing_test_count": int(len(test_failures)),
                                    "used_train_count": int(len(rep_train_smiles)),
                                    "used_test_count": int(len(rep_test_smiles)),
                                    "__eval_y_train": rep_y_train,
                                    "__eval_y_test": rep_y_test,
                                    "__eval_test_smiles": rep_test_smiles,
                                }
                                variants.append((representation_type, train_x, test_x, metadata, example))
                        else:
                            prompt_key = lookup_key + (train_smiles, test_smiles)
                            prompt_scopes = (
                                getattr(config, "descriptor_vector_scopes", ("ga",))
                                if mode in {
                                    "shuffled_descriptor_names",
                                    "shuffled_descriptor_values",
                                    "random_word",
                                    "fixed_descriptor_names_values",
                                    "fixed_random_word_names_values",
                                }
                                else ("ga",)
                            )
                            for descriptor_prompt_scope in prompt_scopes:
                                prompt_flag = (
                                    [True] * active_train_frame.shape[1]
                                    if descriptor_prompt_scope == "full"
                                    else flag
                                )
                                fixed_value_frame = None
                                if mode in {"fixed_descriptor_names_values", "fixed_random_word_names_values"}:
                                    fixed_value_frame = pd.DataFrame(
                                        llm.get_descriptor_values([str(smiles[0])]),
                                        columns=llm.property_names,
                                    )
                                train_embedding, test_embedding, example, real_names, display_names, value_source_names = (
                                    _selected_prompt_embeddings(
                                        llm, active_train_frame, active_test_frame,
                                        prompt_flag, mode, prompt_key, config,
                                        fixed_value_frame=fixed_value_frame,
                                    )
                                )
                                metadata = {
                                    "descriptor_prompt_scope": descriptor_prompt_scope,
                                    "descriptor_scope": (
                                        "full_with_duplicates"
                                        if descriptor_prompt_scope == "full"
                                        else descriptor_scope
                                    ),
                                    "selected_descriptor_count": len(real_names),
                                    "variant_descriptor_names": real_names,
                                }
                                if mode in {
                                    "shuffled_descriptor_names",
                                    "random_word",
                                    "fixed_descriptor_names_values",
                                    "fixed_random_word_names_values",
                                }:
                                    metadata["descriptor_name_mapping"] = json.dumps(
                                        dict(zip(real_names, display_names)), ensure_ascii=False
                                    )
                                    metadata["descriptor_name_control"] = mode
                                if mode == "shuffled_descriptor_values":
                                    metadata["descriptor_value_mapping"] = json.dumps(
                                        dict(zip(real_names, value_source_names)), ensure_ascii=False
                                    )
                                if mode in {"fixed_descriptor_names_values", "fixed_random_word_names_values"}:
                                    metadata["descriptor_value_control"] = "fixed_dataset_index_0"
                                    metadata["fixed_value_smiles"] = str(smiles[0])
                                variant_name = (
                                    f"{descriptor_prompt_scope}_descriptors"
                                    if mode in {
                                        "shuffled_descriptor_names",
                                        "shuffled_descriptor_values",
                                        "random_word",
                                        "fixed_descriptor_names_values",
                                        "fixed_random_word_names_values",
                                    }
                                    else "default"
                                )
                                variants.append((variant_name, train_embedding, test_embedding, metadata, example))

                        for variant, train_x, test_x, metadata, example in variants:
                            variant_dir = base_dir / variant
                            variant_dir.mkdir(parents=True, exist_ok=True)
                            metadata = dict(metadata)
                            variant_descriptor_names = metadata.pop(
                                "variant_descriptor_names", selected_names
                            )
                            if config.save_prompt_examples and example:
                                (variant_dir / "prompt_example.txt").write_text(example, encoding="utf-8")
                                _append_dataset_prompt_examples(
                                    config, mode, dataset, split_method, fold,
                                    model_name, variant, example, max_examples=5,
                                )
                            pd.DataFrame({"descriptor": variant_descriptor_names}).to_csv(
                                variant_dir / "selected_descriptors.csv", index=False
                            )
                            if "descriptor_name_mapping" in metadata:
                                mapping = json.loads(metadata["descriptor_name_mapping"])
                                pd.DataFrame(
                                    mapping.items(), columns=["real_descriptor", "displayed_descriptor"]
                                ).to_csv(variant_dir / "descriptor_name_mapping.csv", index=False)
                            if "descriptor_value_mapping" in metadata:
                                mapping = json.loads(metadata["descriptor_value_mapping"])
                                pd.DataFrame(
                                    mapping.items(), columns=["displayed_descriptor", "value_source_descriptor"]
                                ).to_csv(variant_dir / "descriptor_value_mapping.csv", index=False)
                            variant_y_train = metadata.pop("__eval_y_train", eval_y_train)
                            variant_y_test = metadata.pop("__eval_y_test", eval_y_test)
                            variant_test_smiles = metadata.pop("__eval_test_smiles", eval_test_smiles)
                            metrics = _evaluate(
                                model_name, task_type, train_x, variant_y_train, test_x, variant_y_test,
                                variant_test_smiles, variant_dir, config,
                            )
                            row = {**common, "variant": variant, **metadata, **metrics}
                            rows.append(row)
                            pd.DataFrame(rows).to_csv(run_root / "fold_metrics.csv", index=False)
        finally:
            _release_llm(llm)

    result = pd.DataFrame(rows)
    result.to_csv(run_root / "fold_metrics.csv", index=False)
    _save_split_csvs(result, run_root, "fold_metrics")
    if skipped_rows:
        pd.DataFrame(skipped_rows).to_csv(run_root / "missing_or_invalid_flags.csv", index=False)
    if skipped_representation_rows:
        pd.DataFrame(skipped_representation_rows).drop_duplicates(
            subset=[
                "dataset", "split_method", "fold", "downstream_model",
                "subset", "dataset_index", "smiles", "representation_type",
            ]
        ).to_csv(run_root / "skipped_representations.csv", index=False)
    if representation_count_rows:
        pd.DataFrame(representation_count_rows).to_csv(
            run_root / "representation_missing_counts.csv", index=False
        )
    if not result.empty:
        group_columns = [
            "experiment", "dataset", "split_method", "task_type",
            "downstream_model", "descriptor_scope", "variant",
        ]
        for optional_group in ("representation_compare_mode", "descriptor_vector_scope", "descriptor_prompt_scope"):
            if optional_group in result.columns and optional_group not in group_columns:
                group_columns.append(optional_group)
        excluded = set(group_columns + ["run_id", "fold", "selected_descriptor_count", "descriptor_name_mapping", "projected_block", "projection_dim"])
        metric_columns = [column for column in result.columns if column not in excluded]
        summary_rows = []
        for key, group in result.groupby(group_columns, dropna=False):
            row = dict(zip(group_columns, key))
            row["fold_count"] = int(group["fold"].nunique())
            for metric in metric_columns:
                values = pd.to_numeric(group[metric], errors="coerce").to_numpy(float)
                if np.isfinite(values).any():
                    row[f"{metric}_mean"] = float(np.nanmean(values))
                    row[f"{metric}_std"] = float(np.nanstd(values))
            summary_rows.append(row)
        summary_frame = pd.DataFrame(summary_rows)
        summary_frame.to_csv(run_root / "summary.csv", index=False)
        _save_split_csvs(summary_frame, run_root, "summary")
    print(f"Saved ablation outputs to {run_root}")
    return result


def run_feature_selection_ablation(
    config: FeatureSelectionConfig | None = None,
) -> pd.DataFrame:
    """Compare selectors using K from each matching 5.3 GA ``full_flag``.

    The GA flag itself is not applied as the selected subset here.  Its number
    of active bits defines the feature budget K; each competing selector then
    chooses its own K descriptors using only the outer training targets.
    """
    config = config or FeatureSelectionConfig()
    registry = GAFlagRegistry(config.ga_result_root, config.ga_manifest_csv)
    run_id = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S_%f")
    run_root = Path(config.result_root) / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    registry.to_frame().to_csv(run_root / "ga_flag_inventory.csv", index=False)

    required_flag_models = (
        [config.shared_flag_source_model]
        if config.shared_flag_source_model is not None
        else config.downstream_models
    )
    missing_keys = []
    for split_method in config.split_methods:
        missing_keys.extend(
            registry.missing_keys(
                config.datasets,
                [split_method],
                _valid_folds_for_split(split_method, config),
                required_flag_models,
            )
        )
    if missing_keys and config.missing_flag_policy == "error":
        preview = "\n".join(map(str, missing_keys[:20]))
        remainder = len(missing_keys) - min(len(missing_keys), 20)
        suffix = f"\n... and {remainder} more" if remainder else ""
        raise KeyError(
            f"Missing {len(missing_keys)} required GA flag combinations:\n{preview}{suffix}\n"
            "Complete the corresponding 5.3 runs or provide ga_manifest_csv."
        )

    rows, descriptor_rows, skipped_rows = [], [], []
    for dataset in config.datasets:
        smiles, y = DataLoader().load_dataset(dataset)
        smiles, y = np.asarray(smiles), np.asarray(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        task_type = infer_task_type(y)
        llm = _make_llm(config)
        try:
            # This global filtering reproduces the descriptor universe/order
            # used by the 5.3 duplicate-retaining GA full_flag.
            reset_and_filter_descriptors(llm, smiles.tolist())
            for split_method in config.split_methods:
                for fold, (train_idx, test_idx) in enumerate(
                    _split_iterator(smiles, y, split_method, config), start=1
                ):
                    if fold not in config.folds:
                        continue
                    train_smiles = smiles[train_idx].tolist()
                    test_smiles = smiles[test_idx].tolist()
                    train_dataset_indices = np.asarray(train_idx, dtype=int).tolist()
                    test_dataset_indices = np.asarray(test_idx, dtype=int).tolist()
                    y_train, y_test = y[train_idx], y[test_idx]
                    train_frame, _ = descriptor_train_test_frames(
                        llm, train_smiles, test_smiles
                    )

                    for model_name in config.downstream_models:
                        lookup_model = config.shared_flag_source_model or model_name
                        lookup_key = (dataset, split_method, fold, lookup_model)
                        try:
                            ga_flag, ga_flag_space = registry.get_with_space(*lookup_key)
                            if ga_flag_space != "f_regression_k50" or len(ga_flag) != 50:
                                raise ValueError(
                                    "Public GA flags must use exactly 50 f_regression candidates for "
                                    f"{lookup_key}; got space={ga_flag_space!r}, length={len(ga_flag)}"
                                )
                        except (KeyError, ValueError) as exc:
                            skipped_rows.append({
                                "dataset": dataset,
                                "split_method": split_method,
                                "fold": fold,
                                "downstream_model": model_name,
                                "reason": str(exc),
                            })
                            pd.DataFrame(skipped_rows).to_csv(
                                run_root / "missing_or_invalid_flags.csv", index=False
                            )
                            if config.missing_flag_policy == "error":
                                raise
                            print(f"[SKIP] {exc}")
                            continue

                        k = int(sum(ga_flag))
                        model_root = run_root / dataset / split_method / f"fold_{fold}" / model_name
                        model_root.mkdir(parents=True, exist_ok=True)
                        ga_flag_filename = "ga_candidate_flag_50.txt"
                        (model_root / ga_flag_filename).write_text(
                            "".join("1" if keep else "0" for keep in ga_flag), encoding="utf-8"
                        )

                        for method in config.feature_selection_methods:
                            selector = descriptor_selection().fit_feature_selector(
                                train_frame,
                                y_train,
                                k=k,
                                method=method,
                                **config.feature_selection_params.get(method, {}),
                            )
                            selected_names = list(selector.selected_columns)
                            selected_set = set(selected_names)
                            selected_flag = [
                                name in selected_set for name in llm.property_names
                            ]
                            method_root = model_root / method / f"k_{k}"
                            method_root.mkdir(parents=True, exist_ok=True)
                            pd.DataFrame({"descriptor": selected_names}).to_csv(
                                method_root / "selected_descriptors.csv", index=False
                            )
                            if config.save_prompt_examples:
                                prompt = llm._create_prompt(train_smiles[0], selected_flag)
                                (method_root / "prompt_example.txt").write_text(
                                    prompt, encoding="utf-8"
                                )

                            train_embeddings = llm.get_embeddings(
                                train_smiles, flag=selected_flag
                            )
                            test_embeddings = llm.get_embeddings(
                                test_smiles, flag=selected_flag
                            )
                            metrics = _evaluate(
                                model_name, task_type, train_embeddings, y_train,
                                test_embeddings, y_test, test_smiles, method_root, config,
                            )
                            rows.append({
                                "run_id": run_id,
                                "dataset": dataset,
                                "split_method": split_method,
                                "fold": fold,
                                "task_type": task_type,
                                "llm_repo": config.llm_repo,
                                "downstream_model": model_name,
                                "feature_selection_method": method,
                                "k": k,
                                "ga_flag_space": ga_flag_space,
                                "filtered_descriptor_count": len(llm.property_names),
                                **metrics,
                            })
                            for rank, descriptor_name in enumerate(selected_names, start=1):
                                descriptor_rows.append({
                                    "run_id": run_id,
                                    "dataset": dataset,
                                    "split_method": split_method,
                                    "fold": fold,
                                    "downstream_model": model_name,
                                    "feature_selection_method": method,
                                    "k": k,
                                    "descriptor_order": rank,
                                    "descriptor": descriptor_name,
                                })
                            pd.DataFrame(rows).to_csv(
                                run_root / "fold_metrics.csv", index=False
                            )
                            pd.DataFrame(descriptor_rows).to_csv(
                                run_root / "selected_descriptors.csv", index=False
                            )
                            del train_embeddings, test_embeddings
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
        finally:
            _release_llm(llm)

    result = pd.DataFrame(rows)
    result.to_csv(run_root / "fold_metrics.csv", index=False)
    _save_split_csvs(result, run_root, "fold_metrics")
    descriptor_frame = pd.DataFrame(descriptor_rows)
    descriptor_frame.to_csv(
        run_root / "selected_descriptors.csv", index=False
    )
    _save_split_csvs(descriptor_frame, run_root, "selected_descriptors")
    if skipped_rows:
        pd.DataFrame(skipped_rows).to_csv(
            run_root / "missing_or_invalid_flags.csv", index=False
        )
    if not result.empty:
        group_columns = [
            "dataset", "split_method", "task_type", "llm_repo",
            "downstream_model", "feature_selection_method", "k",
        ]
        excluded = set(group_columns + [
            "run_id", "fold", "filtered_descriptor_count", "ga_flag_space"
        ])
        metric_columns = [column for column in result.columns if column not in excluded]
        summary_rows = []
        for key, group in result.groupby(group_columns, dropna=False):
            row = dict(zip(group_columns, key))
            row["fold_count"] = int(group["fold"].nunique())
            for metric in metric_columns:
                values = pd.to_numeric(group[metric], errors="coerce").to_numpy(float)
                if np.isfinite(values).any():
                    row[f"{metric}_mean"] = float(np.nanmean(values))
                    row[f"{metric}_std"] = float(np.nanstd(values))
            summary_rows.append(row)
        summary_frame = pd.DataFrame(summary_rows)
        summary_frame.to_csv(run_root / "summary.csv", index=False)
        _save_split_csvs(summary_frame, run_root, "summary")
    print(f"Saved feature-selection outputs to {run_root}")
    return result

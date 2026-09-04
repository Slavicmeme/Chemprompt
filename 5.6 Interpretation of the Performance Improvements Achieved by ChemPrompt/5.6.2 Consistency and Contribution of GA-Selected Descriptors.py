#!/usr/bin/env python
"""Reconstruct fold descriptors from public GA flags and summarize overlap."""

from __future__ import annotations

import csv
import html
import itertools
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib.pyplot as plt
    from matplotlib_set_diagrams import VennDiagram
    HAS_PNG_VENN = True
except Exception:
    HAS_PNG_VENN = False

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Chemprompt.data.data_loader import DataLoader
from Chemprompt.experiments.ablation import infer_task_type, make_descriptor_engine, reset_and_filter_descriptors
from Chemprompt.feature_selection.descriptor_selection import descriptor_selection
from Chemprompt.utils.data_splitter import DataSplitter

FLAG_CSV = PROJECT_ROOT / "ga_selected_descriptor_flags.csv"
OUTPUT_DIR = str(SCRIPT_DIR / "ga_descriptor_overlap_results")
EXPECTED_FOLDS = {"kfold": 5, "scaffold": 3}
RANDOM_SEED = 42
FLAG_SOURCE_MODEL = "Ridge"


def safe_name(name):
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip(" .")
    return cleaned[:80] or "dataset"


def write_selected_descriptors_txt(data, output_dir):
    out_dir = os.path.join(output_dir, "selected_descriptors_by_dataset_fold")
    os.makedirs(out_dir, exist_ok=True)

    for dataset, folds in data.items():
        path = os.path.join(out_dir, f"{safe_name(dataset)}_selected_descriptors.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"Dataset: {dataset}\n")
            f.write("=" * 80 + "\n\n")

            for fold_name in sorted(folds.keys(), key=lambda name: int(name.split()[-1])):
                descriptors = folds[fold_name]
                f.write(f"{fold_name} ({len(descriptors)} descriptors)\n")
                f.write("-" * 80 + "\n")
                for descriptor in descriptors:
                    f.write(f"{descriptor}\n")
                f.write("\n")


def wrap_items(items, max_chars=34):
    lines = []
    current = ""
    for item in items:
        next_text = item if not current else f"{current}, {item}"
        if len(next_text) <= max_chars:
            current = next_text
        else:
            if current:
                lines.append(current)
            current = item
    if current:
        lines.append(current)
    return lines


def write_svg_venn(path, name, folds):
    keys = list(folds.keys())
    sets = {key: set(values) for key, values in folds.items()}
    colors = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1"]
    ellipses = [
        (300, 230, 145, 235, -90),
        (215, 305, 145, 235, -18),
        (250, 430, 145, 235, 54),
        (350, 430, 145, 235, -54),
        (385, 305, 145, 235, 18),
    ]
    label_pos = [(300, 40), (90, 205), (135, 570), (465, 570), (510, 205)]

    all_five = set.intersection(*(sets[key] for key in keys)) if keys else set()
    all_five_names = sorted(all_five)
    all_five_lines = wrap_items(all_five_names, max_chars=38)

    with open(path, "w", encoding="utf-8") as f:
        f.write('<svg xmlns="http://www.w3.org/2000/svg" width="900" height="700" viewBox="0 0 900 700">\n')
        f.write('<rect width="900" height="700" fill="white"/>\n')
        for (cx, cy, rx, ry, rot), color in zip(ellipses, colors):
            f.write(
                f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" transform="rotate({rot} {cx} {cy})" '
                f'fill="{color}" fill-opacity="0.28" stroke="{color}" stroke-width="3"/>\n'
            )
        for idx, key in enumerate(keys):
            x, y = label_pos[idx]
            f.write(f'<text x="{x}" y="{y}" text-anchor="middle" font-family="Arial" font-size="15" font-weight="700">{html.escape(key)}</text>\n')
            f.write(f'<text x="{x}" y="{y + 19}" text-anchor="middle" font-family="Arial" font-size="13">n={len(sets[key])}</text>\n')
        f.write('<circle cx="300" cy="350" r="48" fill="white" fill-opacity="0.82" stroke="#333" stroke-width="1.5"/>\n')
        f.write('<text x="300" y="344" text-anchor="middle" font-family="Arial" font-size="13" font-weight="700">All 5 folds</text>\n')
        f.write(f'<text x="300" y="366" text-anchor="middle" font-family="Arial" font-size="24" font-weight="700">{len(all_five)}</text>\n')
        f.write('<text x="620" y="70" font-family="Arial" font-size="14" font-weight="700">All-five overlap descriptors</text>\n')
        if all_five_lines:
            for idx, text in enumerate(all_five_lines[:26]):
                y = 98 + idx * 21
                f.write(f'<text x="620" y="{y}" font-family="Arial" font-size="12">{html.escape(text)}</text>\n')
            if len(all_five_lines) > 26:
                f.write('<text x="620" y="665" font-family="Arial" font-size="12">See CSV for full descriptor list.</text>\n')
        else:
            f.write('<text x="620" y="98" font-family="Arial" font-size="12">No shared descriptors.</text>\n')
        f.write("</svg>\n")


def build_exclusive_subset_sizes(keys, sets):
    subset_sizes = {}
    universe = set().union(*(sets[key] for key in keys))

    for mask in itertools.product([0, 1], repeat=len(keys)):
        if not any(mask):
            continue

        included = [sets[key] for key, bit in zip(keys, mask) if bit]
        excluded = [sets[key] for key, bit in zip(keys, mask) if not bit]
        subset = set.intersection(*included)
        if excluded:
            subset -= set.union(*excluded)
        subset_sizes[mask] = len(subset & universe)

    return subset_sizes


def expand_venn_diagram_axes(ax, diagram, pad_fraction=0.20):
    """Keep matplotlib-set-diagrams output from being cropped on one side."""
    try:
        import numpy as np

        origins = np.asarray(diagram.origins, dtype=float)
        radii = np.asarray(diagram.radii, dtype=float)
        xmin = float(np.min(origins[:, 0] - radii))
        xmax = float(np.max(origins[:, 0] + radii))
        ymin = float(np.min(origins[:, 1] - radii))
        ymax = float(np.max(origins[:, 1] + radii))
    except Exception:
        ax.relim()
        ax.autoscale_view()
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()

    xpad = max((xmax - xmin) * pad_fraction, 0.25)
    ypad = max((ymax - ymin) * pad_fraction, 0.25)
    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(ymin - ypad, ymax + ypad)
    ax.set_aspect("equal", adjustable="box")
    for artist in list(ax.patches) + list(ax.collections) + list(ax.texts):
        artist.set_clip_on(False)


def save_overlap(name, folds):
    out = os.path.join(OUTPUT_DIR, safe_name(name))
    os.makedirs(out, exist_ok=True)

    rows = []
    name_rows = []
    keys = list(folds.keys())
    sets = {key: set(values) for key, values in folds.items()}
    level_name = {1: "Single", 2: "Pair", 3: "Triple", 4: "Quadruple", 5: "All Five"}

    for r in range(1, len(keys) + 1):
        for comb in itertools.combinations(keys, r):
            overlap = sorted(set.intersection(*(sets[key] for key in comb)))
            rows.append(
                {
                    "Overlap Level": level_name.get(r, f"{r}-Fold"),
                    "Fold Combination": " & ".join(comb),
                    "Count": len(overlap),
                    "Descriptor List": ";".join(overlap),
                }
            )
            name_rows.append(
                {
                    "Overlap Level": level_name.get(r, f"{r}-Fold"),
                    "Fold Combination": " & ".join(comb),
                    "Descriptors": overlap,
                }
            )
            descriptor_text = "; ".join(overlap) if overlap else "(none)"
            print(f'{" & ".join(comb)} : {descriptor_text}')

    csv_path = os.path.join(out, "descriptor_overlap.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["Overlap Level", "Fold Combination", "Count", "Descriptor List"])
        writer.writeheader()
        writer.writerows(rows)

    names_csv_path = os.path.join(out, "overlap_descriptor_names.csv")
    max_descriptors = max((len(row["Descriptors"]) for row in name_rows), default=0)
    descriptor_columns = [f"Descriptor {idx}" for idx in range(1, max_descriptors + 1)]
    wide_name_rows = []
    for row in name_rows:
        wide_row = {
            "Overlap Level": row["Overlap Level"],
            "Fold Combination": row["Fold Combination"],
        }
        for idx, descriptor in enumerate(row["Descriptors"], start=1):
            wide_row[f"Descriptor {idx}"] = descriptor
        wide_name_rows.append(wide_row)

    with open(names_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["Overlap Level", "Fold Combination"] + descriptor_columns)
        writer.writeheader()
        writer.writerows(wide_name_rows)

    if len(keys) == 5:
        write_svg_venn(os.path.join(out, "venn5.svg"), name, folds)
        if HAS_PNG_VENN:
            try:
                subset_sizes = build_exclusive_subset_sizes(keys, sets)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", module="matplotlib_set_diagrams")
                    fig, ax = plt.subplots(figsize=(8, 8))
                    diagram = VennDiagram(subset_sizes, set_labels=keys, ax=ax)
                    for subset_id, label_artist in diagram.subset_label_artists.items():
                        count = subset_sizes.get(tuple(subset_id), 0)
                        label_artist.set_text(str(count))
                        if count > 0 and sum(subset_id) >= 4:
                            label_artist.set_color("#0072B2")
                            label_artist.set_fontweight("bold")
                            label_artist.set_bbox(
                                {
                                    "facecolor": "#FFF3B0",
                                    "edgecolor": "#0072B2",
                                    "boxstyle": "round,pad=0.18",
                                    "alpha": 0.95,
                                }
                            )
                        else:
                            label_artist.set_color("black")
                        label_artist.set_clip_on(False)
                for label_artist in getattr(diagram, "set_label_artists", []):
                    if label_artist is not None:
                        label_artist.set_clip_on(False)
                expand_venn_diagram_axes(ax, diagram, pad_fraction=0.20)
                plt.savefig(os.path.join(out, "5venn.png"), dpi=300, bbox_inches="tight", pad_inches=0.22)
                plt.close()
            except Exception as exc:
                print(f"PNG Venn failed ({exc}); wrote venn5.svg instead.")
        else:
            print("matplotlib-set-diagrams not installed; wrote venn5.svg instead of PNG.")
    else:
        print(f"{name}: expected 5 folds, found {len(keys)}; skip Venn diagram.")


def reconstruct_selected_descriptors():
    flags = pd.read_csv(FLAG_CSV, dtype={"flag": str}).fillna("")
    required = {"dataset", "split_method", "fold", "downstream_model", "flag"}
    missing = required - set(flags.columns)
    if missing:
        raise ValueError(f"GA flag manifest is missing columns: {sorted(missing)}")
    flags["fold"] = pd.to_numeric(flags["fold"], errors="raise").astype(int)
    flags = flags[flags["downstream_model"].eq(FLAG_SOURCE_MODEL)]
    output = {}
    loader = DataLoader()
    for dataset, dataset_flags in flags.groupby("dataset", sort=False):
        smiles, y = loader.load_dataset(dataset)
        smiles, y = np.asarray(smiles), np.asarray(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        engine = make_descriptor_engine()
        reset_and_filter_descriptors(engine, smiles.tolist())
        raw_names = list(engine._descriptor_funcs.keys())
        for split_method, split_flags in dataset_flags.groupby("split_method", sort=False):
            expected = EXPECTED_FOLDS.get(split_method)
            if expected is None:
                print(f"[SKIP split] {dataset}/{split_method}")
                continue
            split_input = smiles if split_method == "scaffold" else np.arange(len(smiles))
            splitter = DataSplitter(split_input, y, num_folds=expected, random_seed=RANDOM_SEED)
            folds = {}
            for fold, (train_idx, _) in enumerate(
                splitter.get_split_indices(split_method=split_method, task_type=infer_task_type(y)), start=1
            ):
                match = split_flags[split_flags["fold"].eq(fold)]
                if len(match) != 1:
                    print(f"[SKIP flag] {dataset}/{split_method}/fold {fold}: found {len(match)} rows")
                    continue
                flag = str(match.iloc[0]["flag"]).strip()
                if len(flag) != 50 or set(flag) - {"0", "1"}:
                    raise ValueError(f"Invalid 50-bit flag for {dataset}/{split_method}/fold {fold}")
                train_smiles, y_train = smiles[train_idx].tolist(), y[train_idx]
                values = engine.get_descriptor_values(train_smiles)
                frame = pd.DataFrame(values, columns=engine.property_names)
                selector = descriptor_selection().fit_feature_selector(frame, y_train, k=50, method="f_regression")
                if len(selector.selected_indices) != 50:
                    raise ValueError(f"Expected 50 candidates for {dataset}/{split_method}/fold {fold}")
                selected = [
                    raw_names[int(index)]
                    for keep, index in zip(flag, selector.selected_indices)
                    if keep == "1"
                ]
                folds[f"Fold {fold}"] = selected
                fold_dir = Path(OUTPUT_DIR) / "selected_descriptors" / safe_name(dataset) / split_method / f"fold_{fold}"
                fold_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"Descriptor": selected}).to_csv(fold_dir / "names.csv", index=False)
            if len(folds) == expected:
                output[f"{dataset}_{split_method}"] = folds
            else:
                print(f"[SKIP incomplete] {dataset}/{split_method}: {len(folds)}/{expected} folds")
    return output


def write_overlap_count_workbook(data):
    path = Path(OUTPUT_DIR) / "descriptor_overlap_counts.xlsx"
    rows = []
    for name, folds in data.items():
        keys = list(folds)
        sets = {key: set(value) for key, value in folds.items()}
        for size in range(1, len(keys) + 1):
            for combination in itertools.combinations(keys, size):
                overlap = set.intersection(*(sets[key] for key in combination))
                rows.append({"Dataset_Split": name, "Number_of_Folds": size, "Fold_Combination": " & ".join(combination), "Count": len(overlap), "Descriptors": ";".join(sorted(overlap))})
    pd.DataFrame(rows).to_excel(path, index=False)
    return path


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    data = reconstruct_selected_descriptors()
    if not data:
        raise RuntimeError("No complete dataset/split flag groups were found.")
    write_selected_descriptors_txt(data, OUTPUT_DIR)
    workbook = write_overlap_count_workbook(data)
    for name, folds in data.items():
        print("=" * 40, name, "=" * 40)
        save_overlap(name, folds)
    print(f"[OUTPUT] {Path(OUTPUT_DIR).resolve()}")
    print(f"[OUTPUT] {workbook.resolve()}")


if __name__ == "__main__":
    main()

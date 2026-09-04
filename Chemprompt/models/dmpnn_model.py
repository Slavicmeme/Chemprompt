"""Chemprop 1.6.1 D-MPNN wrapper with outer train/test splits."""

from __future__ import annotations

import shutil
import tempfile
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from Chemprompt.models.baseline_utils import evaluate_arrays, resolve_device, set_global_seed


class ChempropDMPNNModel:
    """Train a Chemprop 1.6.1 directed MPNN on one outer fold.

    Chemprop 1.6.1 requires a validation input for checkpoint selection. To
    match this project's RNN/LSTM train/test-only protocol, no samples are held
    out: the complete outer-train CSV is also used as the checkpoint-selection
    input. The outer test set is used only after selection. The official
    Chemprop checkpoint is kept only when ``save_pth=True``.
    """

    def __init__(
        self,
        task_type: str,
        epochs: int = 50,
        batch_size: int = 50,
        hidden_size: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
        ffn_num_layers: int = 2,
        device: str = "cuda:0",
        random_seed: int = 42,
        save_pth: bool = False,
        checkpoint_dir: Path | str = "./model/D-MPNN",
        adapter_dir: Path | str = "./MPNN_adapter",
    ):
        self.task_type = task_type
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.hidden_size = int(hidden_size)
        self.depth = int(depth)
        self.dropout = float(dropout)
        self.ffn_num_layers = int(ffn_num_layers)
        self.device = resolve_device(device)
        self.random_seed = int(random_seed)
        self.save_pth = bool(save_pth)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.adapter_dir = Path(adapter_dir)

    @staticmethod
    def _require_chemprop():
        try:
            import chemprop
            from chemprop.args import TrainArgs
            from chemprop.data import get_data
            from chemprop.train import run_training
        except ImportError as exc:
            raise ImportError(
                "D-MPNN baseline requires chemprop==1.6.1. "
                "Install it in the ChemPrompt environment."
            ) from exc
        version = getattr(chemprop, "__version__", "unknown")
        if version != "1.6.1":
            raise RuntimeError(
                f"ChempropDMPNNModel targets chemprop==1.6.1, found {version}."
            )
        return TrainArgs, get_data, run_training

    @staticmethod
    def _write_csv(path: Path, smiles, y) -> list[str]:
        y = np.asarray(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        target_columns = [f"task_{index}" for index in range(y.shape[1])]
        frame = pd.DataFrame(y, columns=target_columns)
        frame.insert(0, "smiles", list(smiles))
        frame.to_csv(path, index=False)
        return target_columns

    def _argument_list(
        self,
        train_csv,
        val_csv,
        save_dir,
    ) -> list[str]:
        dataset_type = "regression" if self.task_type == "regression" else "classification"
        # Use a training objective-like metric on the duplicated outer-train
        # selection input. Final project metrics are computed independently
        # from outer-test predictions below.
        validation_metric = (
            "mse" if dataset_type == "regression" else "binary_cross_entropy"
        )
        args = [
            "--data_path", str(train_csv),
            "--separate_val_path", str(val_csv),
            "--dataset_type", dataset_type,
            "--metric", validation_metric,
            "--save_dir", str(save_dir),
            "--epochs", str(self.epochs),
            "--batch_size", str(self.batch_size),
            "--hidden_size", str(self.hidden_size),
            "--depth", str(self.depth),
            "--dropout", str(self.dropout),
            "--ffn_num_layers", str(self.ffn_num_layers),
            "--num_workers", "0",
            "--seed", str(self.random_seed),
            "--pytorch_seed", str(self.random_seed),
            "--quiet",
        ]
        if self.device.type == "cuda":
            args.extend(["--gpu", str(self.device.index or 0)])
        else:
            args.append("--no_cuda")
        return args

    @staticmethod
    def _copy_checkpoint(source: Path, destination_dir: Path, checkpoint_name: str) -> str:
        destination_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = checkpoint_name.replace("/", "_").replace(" ", "_")
        destination = destination_dir / f"{stamp}_{safe_name}.pth"
        shutil.copy2(source, destination)
        return str(destination)

    def fit_adapter(
        self,
        train_smiles,
        train_y,
        checkpoint_name: str,
    ) -> tuple[str, dict[str, float], dict[str, object]]:
        """Train Chemprop D-MPNN and save a reusable embedding adapter checkpoint."""
        TrainArgs, get_data, run_training = self._require_chemprop()
        set_global_seed(self.random_seed)

        with tempfile.TemporaryDirectory(prefix="chemprompt_dmpnn_adapter_") as temp_root:
            temp_root = Path(temp_root)
            train_csv = temp_root / "train.csv"
            target_columns = self._write_csv(train_csv, train_smiles, train_y)
            chemprop_save_dir = temp_root / "chemprop_run"

            args = TrainArgs().parse_args(
                self._argument_list(
                    train_csv,
                    train_csv,
                    chemprop_save_dir,
                )
            )
            args.task_names = target_columns
            data = get_data(path=str(train_csv), args=args)
            args.features_size = data.features_size()
            run_training(args=args, data=data)

            metrics = {}

            source = chemprop_save_dir / "model_0" / "model.pt"
            adapter_path = self._copy_checkpoint(
                source,
                self.adapter_dir,
                checkpoint_name,
            )
            metadata = {
                "adapter_path": adapter_path,
                "checkpoint_name": checkpoint_name,
                "task_type": self.task_type,
                "target_columns": target_columns,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "hidden_size": self.hidden_size,
                "depth": self.depth,
                "dropout": self.dropout,
                "ffn_num_layers": self.ffn_num_layers,
                "random_seed": self.random_seed,
                "train_size": len(train_smiles),
            }
            metadata_path = Path(adapter_path).with_suffix(".json")
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            metadata["metadata_path"] = str(metadata_path)

        return adapter_path, metrics, metadata

    def extract_embeddings(
        self,
        adapter_path: Path | str,
        smiles,
        fingerprint_type: str = "MPN",
    ) -> np.ndarray:
        """Load a saved Chemprop checkpoint and return molecular fingerprints."""
        self._require_chemprop()
        import torch
        from chemprop.data import MoleculeDataLoader, get_data
        from chemprop.utils import load_checkpoint

        adapter_path = Path(adapter_path)
        device = self.device
        with tempfile.TemporaryDirectory(prefix="chemprompt_dmpnn_embed_") as temp_root:
            temp_root = Path(temp_root)
            inference_csv = temp_root / "inference.csv"
            target_columns = self._write_csv(
                inference_csv,
                smiles,
                np.zeros((len(smiles), 1), dtype=float),
            )
            # Chemprop 1.6.1 ``PredictArgs`` does not expose ``target_columns``,
            # while ``get_data(args=...)`` expects that attribute.  Pass the
            # inference CSV schema explicitly instead of routing through
            # PredictArgs.  The dummy target is ignored by fingerprint
            # extraction but keeps MoleculeDataset construction consistent.
            data = get_data(
                path=str(inference_csv),
                smiles_columns=["smiles"],
                target_columns=target_columns,
            )
            loader = MoleculeDataLoader(
                dataset=data,
                batch_size=self.batch_size,
                num_workers=0,
                shuffle=False,
            )
            model = load_checkpoint(str(adapter_path), device=device)
            model.eval()
            embeddings = []
            for batch in loader:
                mol_batch = batch.batch_graph()
                features_batch = batch.features()
                atom_descriptors_batch = batch.atom_descriptors()
                atom_features_batch = batch.atom_features()
                bond_descriptors_batch = batch.bond_descriptors()
                bond_features_batch = batch.bond_features()
                with torch.no_grad():
                    fingerprint = model.fingerprint(
                        mol_batch,
                        features_batch,
                        atom_descriptors_batch,
                        atom_features_batch,
                        bond_descriptors_batch,
                        bond_features_batch,
                        fingerprint_type=fingerprint_type,
                    )
                embeddings.append(fingerprint.detach().cpu().numpy())
        return np.concatenate(embeddings, axis=0)

    def fit_predict(
        self,
        train_smiles,
        train_y,
        test_smiles,
        test_y,
        checkpoint_name: str,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, float], str | None]:
        TrainArgs, get_data, run_training = self._require_chemprop()
        set_global_seed(self.random_seed)

        with tempfile.TemporaryDirectory(prefix="chemprompt_dmpnn_") as temp_root:
            temp_root = Path(temp_root)
            train_csv = temp_root / "train.csv"
            target_columns = self._write_csv(train_csv, train_smiles, train_y)
            chemprop_save_dir = temp_root / "chemprop_run"

            args = TrainArgs().parse_args(
                # No held-out validation samples: Chemprop receives the complete
                # outer train as both optimization and checkpoint-selection data.
                self._argument_list(
                    train_csv,
                    train_csv,
                    chemprop_save_dir,
                )
            )
            # chemprop.train.cross_validate normally initializes these fields
            # before calling run_training. This wrapper calls run_training with
            # explicit outer-fold paths, so reproduce that 1.6.1 initialization.
            args.task_names = target_columns
            data = get_data(path=str(train_csv), args=args)
            args.features_size = data.features_size()
            run_training(args=args, data=data)

            from chemprop.args import PredictArgs
            from chemprop.train import make_predictions

            source = chemprop_save_dir / "model_0" / "model.pt"
            test_csv = temp_root / "test.csv"
            self._write_csv(test_csv, test_smiles, test_y)
            predict_args = PredictArgs().parse_args([
                "--test_path", str(test_csv),
                "--preds_path", str(chemprop_save_dir / "test_preds.csv"),
                "--checkpoint_path", str(source),
                "--num_workers", "0",
            ])
            if self.device.type == "cuda":
                predict_args.gpu = self.device.index or 0
            else:
                predict_args.cuda = False
            y_score = np.asarray(make_predictions(args=predict_args), dtype=float)
            if self.task_type == "regression":
                y_pred = y_score
                score_for_metrics = None
            else:
                y_pred = (y_score >= 0.5).astype(int)
                score_for_metrics = y_score
            metrics = evaluate_arrays(
                self.task_type,
                test_y,
                y_pred,
                score_for_metrics,
                y_reference=test_y,
            )

            checkpoint_path = None
            if self.save_pth:
                checkpoint_path = self._copy_checkpoint(
                    source, self.checkpoint_dir, checkpoint_name
                )

        return y_pred, score_for_metrics, metrics, checkpoint_path

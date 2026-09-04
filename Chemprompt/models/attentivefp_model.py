"""Dataset-trained PyTorch Geometric AttentiveFP baseline."""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

from Chemprompt.models.baseline_utils import evaluate_arrays, resolve_device, set_global_seed


def _one_hot(value, choices) -> list[float]:
    return [float(value == choice) for choice in choices] + [float(value not in choices)]


def _atom_features(atom) -> list[float]:
    return (
        _one_hot(atom.GetAtomicNum(), [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53])
        + _one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
        + _one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
        + _one_hot(
            atom.GetHybridization(),
            [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
            ],
        )
        + _one_hot(
            atom.GetChiralTag(),
            [
                Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
                Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
                Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
                Chem.rdchem.ChiralType.CHI_OTHER,
            ],
        )
        + [
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            float(atom.GetTotalNumHs()) / 4.0,
            float(atom.GetMass()) / 200.0,
        ]
    )


def _bond_features(bond) -> list[float]:
    return (
        _one_hot(
            bond.GetBondType(),
            [
                Chem.rdchem.BondType.SINGLE,
                Chem.rdchem.BondType.DOUBLE,
                Chem.rdchem.BondType.TRIPLE,
                Chem.rdchem.BondType.AROMATIC,
            ],
        )
        + _one_hot(
            bond.GetStereo(),
            [
                Chem.rdchem.BondStereo.STEREONONE,
                Chem.rdchem.BondStereo.STEREOANY,
                Chem.rdchem.BondStereo.STEREOZ,
                Chem.rdchem.BondStereo.STEREOE,
                Chem.rdchem.BondStereo.STEREOCIS,
                Chem.rdchem.BondStereo.STEREOTRANS,
            ],
        )
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
    )


class AttentiveFPModel:
    """Train AttentiveFP from scratch on each outer-fold training set."""

    def __init__(
        self,
        task_type: str,
        epochs: int = 100,
        batch_size: int = 64,
        hidden_channels: int = 200,
        num_layers: int = 2,
        num_timesteps: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str = "cuda:0",
        random_seed: int = 42,
        save_pth: bool = False,
        checkpoint_dir: Path | str = "./model/AttentiveFP",
    ):
        self.task_type = task_type
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.hidden_channels = int(hidden_channels)
        self.num_layers = int(num_layers)
        self.num_timesteps = int(num_timesteps)
        self.dropout = float(dropout)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.device = resolve_device(device)
        self.random_seed = int(random_seed)
        self.save_pth = bool(save_pth)
        self.checkpoint_dir = Path(checkpoint_dir)

    @staticmethod
    def _require_pyg():
        try:
            from torch_geometric.data import Data
            from torch_geometric.loader import DataLoader
            from torch_geometric.nn.models import AttentiveFP
        except ImportError as exc:
            raise ImportError(
                "AttentiveFP requires PyTorch Geometric compatible with the installed "
                "PyTorch/CUDA build. Install torch-geometric in the ChemPrompt environment."
            ) from exc
        return Data, DataLoader, AttentiveFP

    @classmethod
    def _graphs(cls, smiles_list, y):
        Data, _, _ = cls._require_pyg()
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        graphs = []
        for smiles, target in zip(smiles_list, y):
            mol = Chem.MolFromSmiles(str(smiles))
            if mol is None:
                raise ValueError(f"Invalid SMILES passed to AttentiveFP: {smiles}")
            x = torch.tensor([_atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)
            sources, targets, edge_features = [], [], []
            for bond in mol.GetBonds():
                begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                features = _bond_features(bond)
                sources.extend([begin, end])
                targets.extend([end, begin])
                edge_features.extend([features, features])
            edge_width = len(_bond_features(next(iter(mol.GetBonds())))) if mol.GetNumBonds() else 14
            edge_index = torch.tensor([sources, targets], dtype=torch.long)
            edge_attr = torch.tensor(edge_features, dtype=torch.float)
            if not edge_features:
                edge_attr = torch.empty((0, edge_width), dtype=torch.float)
            graphs.append(Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=torch.tensor(target, dtype=torch.float).view(1, -1),
                smiles=str(smiles),
            ))
        return graphs

    def _loss(self, output, target):
        if self.task_type == "regression":
            return F.mse_loss(output, target)
        return F.binary_cross_entropy_with_logits(output, target)

    def fit_predict(
        self,
        train_smiles,
        train_y,
        test_smiles,
        test_y,
        checkpoint_name: str,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, float], str | None]:
        _, DataLoader, PyGAttentiveFP = self._require_pyg()
        set_global_seed(self.random_seed)

        train_y = np.asarray(train_y, dtype=np.float32)
        if train_y.ndim == 1:
            train_y = train_y.reshape(-1, 1)

        target_mean, target_std = None, None
        graph_train_y = train_y
        if self.task_type == "regression":
            target_mean = train_y.mean(axis=0, keepdims=True)
            target_std = train_y.std(axis=0, keepdims=True)
            target_std[target_std == 0] = 1.0
            graph_train_y = (train_y - target_mean) / target_std

        train_graphs = self._graphs(train_smiles, graph_train_y)
        generator = torch.Generator().manual_seed(self.random_seed)
        train_loader = DataLoader(
            train_graphs, batch_size=self.batch_size, shuffle=True, generator=generator
        )

        in_channels = train_graphs[0].x.shape[1]
        edge_dim = train_graphs[0].edge_attr.shape[1]
        out_channels = train_y.shape[1]
        model = PyGAttentiveFP(
            in_channels=in_channels,
            hidden_channels=self.hidden_channels,
            out_channels=out_channels,
            edge_dim=edge_dim,
            num_layers=self.num_layers,
            num_timesteps=self.num_timesteps,
            dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

        best_loss, best_state, best_epoch = float("inf"), None, 0
        for epoch in range(1, self.epochs + 1):
            model.train()
            total_loss, graph_count = 0.0, 0
            for batch in train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                output = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                loss = self._loss(output, batch.y.view(output.shape))
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * batch.num_graphs
                graph_count += batch.num_graphs
            train_loss = total_loss / max(graph_count, 1)
            if train_loss < best_loss:
                best_loss = train_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
        if best_state is not None:
            model.load_state_dict(best_state)

        test_y = np.asarray(test_y, dtype=np.float32)
        if test_y.ndim == 1:
            test_y = test_y.reshape(-1, 1)
        test_graphs = self._graphs(test_smiles, test_y)
        test_loader = DataLoader(test_graphs, batch_size=self.batch_size, shuffle=False)

        outputs = []
        model.eval()
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(self.device)
                outputs.append(
                    model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).cpu().numpy()
                )
        raw_output = np.concatenate(outputs, axis=0)
        if self.task_type == "regression":
            y_pred = raw_output * target_std + target_mean
            y_score = None
        else:
            y_score = 1.0 / (1.0 + np.exp(-raw_output))
            y_pred = (y_score >= 0.5).astype(int)
        metrics = evaluate_arrays(
            self.task_type, test_y, y_pred, y_score, y_reference=test_y
        )

        checkpoint_path = None
        if self.save_pth:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = checkpoint_name.replace("/", "_").replace(" ", "_")
            destination = self.checkpoint_dir / f"{stamp}_{safe_name}.pth"
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": "AttentiveFP",
                "task_type": self.task_type,
                "in_channels": int(in_channels),
                "edge_dim": int(edge_dim),
                "out_channels": int(out_channels),
                "hidden_channels": self.hidden_channels,
                "num_layers": self.num_layers,
                "num_timesteps": self.num_timesteps,
                "dropout": self.dropout,
                "best_epoch": best_epoch,
                "best_train_loss": best_loss,
                "target_mean": target_mean,
                "target_std": target_std,
            }, destination)
            checkpoint_path = str(destination)

        return y_pred, y_score, metrics, checkpoint_path

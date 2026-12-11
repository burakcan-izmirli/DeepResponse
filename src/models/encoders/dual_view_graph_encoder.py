"""Dual-view drug encoder that combines SELFormer and a PyTorch Geometric molecular graph encoder."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rdkit import Chem
except ImportError:
    Chem = None

try:
    from torch_geometric.data import Batch, Data
    from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool
except ImportError:
    Batch = None
    Data = None
    GINEConv = None
    global_max_pool = None
    global_mean_pool = None


_ATOM_FEATURE_CARDINALITIES = (119, 12, 13, 5, 8, 2, 2, 9)
_BOND_FEATURE_CARDINALITIES = (5, 7, 2, 2)

_HYBRIDIZATION_TO_INDEX = {
    "UNSPECIFIED": 0,
    "S": 1,
    "SP": 2,
    "SP2": 3,
    "SP3": 4,
    "SP3D": 5,
    "SP3D2": 6,
}

_BOND_TYPE_TO_INDEX = {
    "SINGLE": 0,
    "DOUBLE": 1,
    "TRIPLE": 2,
    "AROMATIC": 3,
}


def _clip_index(value: int, upper_exclusive: int) -> int:
    return max(0, min(int(value), upper_exclusive - 1))


def _safe_enum_index(value: Any, upper_exclusive: int) -> int:
    try:
        return _clip_index(int(value), upper_exclusive)
    except Exception:
        return 0


def _atom_features(atom) -> list[int]:
    return [
        _clip_index(atom.GetAtomicNum(), _ATOM_FEATURE_CARDINALITIES[0]),
        _clip_index(atom.GetTotalDegree(), _ATOM_FEATURE_CARDINALITIES[1]),
        _clip_index(atom.GetFormalCharge() + 6, _ATOM_FEATURE_CARDINALITIES[2]),
        _safe_enum_index(atom.GetChiralTag(), _ATOM_FEATURE_CARDINALITIES[3]),
        _HYBRIDIZATION_TO_INDEX.get(
            str(atom.GetHybridization()),
            _ATOM_FEATURE_CARDINALITIES[4] - 1,
        ),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
        _clip_index(atom.GetTotalNumHs(), _ATOM_FEATURE_CARDINALITIES[7]),
    ]


def _bond_features(bond) -> list[int]:
    return [
        _BOND_TYPE_TO_INDEX.get(str(bond.GetBondType()), _BOND_FEATURE_CARDINALITIES[0] - 1),
        _safe_enum_index(bond.GetStereo(), _BOND_FEATURE_CARDINALITIES[1]),
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
    ]


@lru_cache(maxsize=16384)
def canonicalize_smiles(smiles: str) -> str:
    """Return canonical SMILES, falling back to methane for invalid input."""
    if Chem is None:
        raise ImportError("RDKit is required for dual_view_graph drug encoding.")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        return "C"
    return Chem.MolToSmiles(mol, canonical=True)


def smiles_to_pyg_graph(smiles: str):
    """Convert a SMILES string into a PyTorch Geometric graph with categorical features."""
    if Chem is None:
        raise ImportError("RDKit is required for dual_view_graph drug encoding.")
    if Data is None:
        raise ImportError("torch_geometric is required for dual_view_graph drug encoding.")

    canonical = canonicalize_smiles(str(smiles))
    mol = Chem.MolFromSmiles(canonical)
    if mol is None or mol.GetNumAtoms() == 0:
        mol = Chem.MolFromSmiles("C")

    atom_rows = [_atom_features(atom) for atom in mol.GetAtoms()]
    edge_index_rows: list[list[int]] = []
    edge_attr_rows: list[list[int]] = []
    for bond in mol.GetBonds():
        begin = int(bond.GetBeginAtomIdx())
        end = int(bond.GetEndAtomIdx())
        features = _bond_features(bond)
        edge_index_rows.extend([[begin, end], [end, begin]])
        edge_attr_rows.extend([features, features])

    x = torch.tensor(atom_rows, dtype=torch.long)
    if edge_index_rows:
        edge_index = torch.tensor(edge_index_rows, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr_rows, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, len(_BOND_FEATURE_CARDINALITIES)), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def _graphs_from_smiles_cache(
    smiles_list: list[str],
    graph_cache: dict[str, Any],
) -> list[Any]:
    graphs = []
    for smiles in smiles_list:
        canonical = canonicalize_smiles(str(smiles))
        if canonical not in graph_cache:
            graph_cache[canonical] = smiles_to_pyg_graph(canonical)
        graphs.append(graph_cache[canonical])
    return graphs



class _CategoricalFeatureEmbedding(nn.Module):
    """Embed and sum multiple categorical graph-token features."""

    def __init__(
        self,
        cardinalities: tuple[int, ...],
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, hidden_dim) for cardinality in cardinalities
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != len(self.embeddings):
            raise ValueError(
                "Categorical graph features must have shape "
                f"(n, {len(self.embeddings)}), got {tuple(features.shape)}."
            )
        out = torch.zeros(
            features.shape[0],
            self.embeddings[0].embedding_dim,
            device=features.device,
            dtype=torch.float32,
        )
        for idx, embedding in enumerate(self.embeddings):
            out = out + embedding(features[:, idx].clamp(min=0, max=embedding.num_embeddings - 1))
        return self.dropout(self.norm(out))


class PyGMolecularGraphEncoder(nn.Module):
    """GINE encoder for RDKit molecular graphs built with PyTorch Geometric."""

    def __init__(
        self,
        encoder_type: str = "gine",
        hidden_dim: int = 256,
        out_dim: int = 256,
        num_layers: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if Batch is None or GINEConv is None:
            raise ImportError(
                "torch_geometric is required for dual_view_graph. "
                "Install torch_geometric before using --drug_representation_mode dual_view_graph."
            )
        self.encoder_type = str(encoder_type).lower()
        if self.encoder_type != "gine":
            raise ValueError(f"Unknown graph_encoder_type: {encoder_type!r}")

        self.hidden_dim = int(hidden_dim)
        self.node_embedding = _CategoricalFeatureEmbedding(
            _ATOM_FEATURE_CARDINALITIES,
            hidden_dim=self.hidden_dim,
            dropout=dropout,
        )
        self.edge_embedding = _CategoricalFeatureEmbedding(
            _BOND_FEATURE_CARDINALITIES,
            hidden_dim=self.hidden_dim,
            dropout=dropout,
        )
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        for _ in range(max(1, int(num_layers))):
            mlp = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim * 2),
                nn.GELU(),
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            )
            self.layers.append(GINEConv(mlp, edge_dim=self.hidden_dim))
            self.norms.append(nn.LayerNorm(self.hidden_dim))

        self.pool_projection = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, batch) -> torch.Tensor:
        x = self.node_embedding(batch.x)
        edge_attr = self.edge_embedding(batch.edge_attr)
        for layer, norm in zip(self.layers, self.norms):
            residual = x
            x = layer(x, batch.edge_index, edge_attr)
            x = norm(residual + self.dropout(F.gelu(x)))

        pooled = torch.cat(
            [
                global_mean_pool(x, batch.batch),
                global_max_pool(x, batch.batch),
            ],
            dim=-1,
        )
        return self.pool_projection(pooled)



class DualViewGraphDrugEncoder(nn.Module):
    """Fuse the SELFormer sequence view and the GINE graph view of a molecule."""

    def __init__(
        self,
        selformer_encoder: nn.Module,
        graph_encoder_type: str = "gine",
        graph_hidden_dim: int = 256,
        graph_num_layers: int = 5,
        graph_dropout: float = 0.15,
        view_fusion: str = "concat",
        view_dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.view_fusion = str(view_fusion).lower()
        if self.view_fusion != "concat":
            raise ValueError(f"Unknown view_fusion: {view_fusion!r}")
        self.selformer_encoder = selformer_encoder
        self.embed_dim = int(selformer_encoder.embed_dim)
        self.graph_encoder = PyGMolecularGraphEncoder(
            encoder_type=graph_encoder_type,
            hidden_dim=int(graph_hidden_dim),
            out_dim=self.embed_dim,
            num_layers=int(graph_num_layers),
            dropout=float(graph_dropout),
        )
        self.selformer_view_projection = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )
        self.graph_view_projection = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )
        self.concat_projection = nn.Sequential(
            nn.Dropout(float(view_dropout)),
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )
        self.output_norm = nn.LayerNorm(self.embed_dim)
        self._graph_cache: dict[str, Any] = {}
        self._last_view_weights: torch.Tensor | None = None

    def _configure_trainable_layers(self, trainable_layers: int) -> None:
        """Delegate staged SELFormer unfreezing to the wrapped encoder."""
        self.selformer_encoder._configure_trainable_layers(trainable_layers)

    def _graphs_from_smiles(self, smiles_list: list[str]) -> list[Any]:
        return _graphs_from_smiles_cache(smiles_list, self._graph_cache)

    def get_last_view_weights(self) -> torch.Tensor | None:
        """Return fixed equal two-view weights from the most recent encoding."""
        return self._last_view_weights

    def encode_smiles(self, smiles_list: list[str]) -> torch.Tensor:
        """Encode SMILES with both the SELFormer and the graph view."""
        device = next(self.parameters()).device
        selformer_emb = self.selformer_encoder.encode_smiles(smiles_list)
        graphs = self._graphs_from_smiles(smiles_list)
        graph_batch = Batch.from_data_list(graphs).to(device)
        graph_emb = self.graph_encoder(graph_batch)

        view_tokens = torch.stack(
            [
                self.selformer_view_projection(selformer_emb),
                self.graph_view_projection(graph_emb),
            ],
            dim=1,
        )
        fused = self.concat_projection(view_tokens.flatten(start_dim=1))
        self._last_view_weights = torch.full(
            (len(smiles_list), 2, 1),
            0.5,
            device=fused.device,
            dtype=fused.dtype,
        )
        return self.output_norm(fused)

    @torch.no_grad()
    def encode_batch(self, smiles_list: list[str], batch_size: int = 32) -> torch.Tensor:
        """Encode a large list of SMILES in batches."""
        embeddings = []
        for i in range(0, len(smiles_list), batch_size):
            embeddings.append(self.encode_smiles(smiles_list[i : i + batch_size]).cpu())
        return torch.cat(embeddings, dim=0)

    def forward(self, smiles_list: list[str]) -> torch.Tensor:
        return self.encode_smiles(smiles_list)


class GraphOnlyDrugEncoder(nn.Module):
    """Drug encoder that uses only the GINE molecular graph view."""

    def __init__(
        self,
        graph_encoder_type: str = "gine",
        graph_hidden_dim: int = 256,
        graph_num_layers: int = 5,
        graph_dropout: float = 0.15,
        embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.graph_encoder = PyGMolecularGraphEncoder(
            encoder_type=graph_encoder_type,
            hidden_dim=int(graph_hidden_dim),
            out_dim=self.embed_dim,
            num_layers=int(graph_num_layers),
            dropout=float(graph_dropout),
        )
        self.output_norm = nn.LayerNorm(self.embed_dim)
        self._graph_cache: dict[str, Any] = {}
        self._last_view_weights: torch.Tensor | None = None

    def _configure_trainable_layers(self, trainable_layers: int) -> None:
        """Graph-only mode has no SELFormer layers to freeze or unfreeze."""
        return

    def get_last_view_weights(self) -> torch.Tensor | None:
        """Return synthetic two-view weights: 0 for SELFormer, 1 for graph."""
        return self._last_view_weights

    def encode_smiles(self, smiles_list: list[str]) -> torch.Tensor:
        """Encode SMILES using only the graph encoder."""
        device = next(self.parameters()).device
        graphs = _graphs_from_smiles_cache(smiles_list, self._graph_cache)
        graph_batch = Batch.from_data_list(graphs).to(device)
        graph_emb = self.output_norm(self.graph_encoder(graph_batch))
        weights = torch.zeros(
            len(smiles_list),
            2,
            1,
            device=graph_emb.device,
            dtype=graph_emb.dtype,
        )
        weights[:, 1, :] = 1.0
        self._last_view_weights = weights.detach()
        return graph_emb

    @torch.no_grad()
    def encode_batch(self, smiles_list: list[str], batch_size: int = 32) -> torch.Tensor:
        """Encode a large list of SMILES in batches."""
        embeddings = []
        for i in range(0, len(smiles_list), batch_size):
            embeddings.append(self.encode_smiles(smiles_list[i : i + batch_size]).cpu())
        return torch.cat(embeddings, dim=0)

    def forward(self, smiles_list: list[str]) -> torch.Tensor:
        return self.encode_smiles(smiles_list)


__all__ = [
    "DualViewGraphDrugEncoder",
    "GraphOnlyDrugEncoder",
    "PyGMolecularGraphEncoder",
    "canonicalize_smiles",
    "smiles_to_pyg_graph",
]

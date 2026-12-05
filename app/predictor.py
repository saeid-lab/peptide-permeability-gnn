from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Draw import rdMolDraw2D
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool

ATOM_VOCAB = ["C", "N", "O", "S", "F", "Cl", "Br"]
HYB_VOCAB = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
]
BOND_VOCAB = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

DEFAULT_CKPT_PATH = Path(__file__).resolve().parent.parent / "models" / "gnn_best.pt"


class PeptideGNN(nn.Module):
    def __init__(self, in_dim, edge_dim, desc_dim, hidden_dim=64, num_layers=3, dropout=0.15):
        super().__init__()
        self.node_enc = nn.Linear(in_dim, hidden_dim)
        self.edge_enc = nn.Linear(edge_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(mlp, edge_dim=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.dropout = nn.Dropout(dropout)
        self.pool_norm = nn.LayerNorm(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + desc_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch, desc):
        h = self.node_enc(x)
        e = self.edge_enc(edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index, e)
            h_new = torch.relu(norm(h_new))
            h_new = self.dropout(h_new)
            h = h + h_new
        g_pool = self.pool_norm(torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1))
        g = torch.cat([g_pool, desc], dim=-1)
        return self.head(g).squeeze(-1)


_CACHE = {}


def load_model(ckpt_path: Path = DEFAULT_CKPT_PATH):
    key = str(ckpt_path)
    if key not in _CACHE:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = PeptideGNN(**ckpt["config"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _CACHE[key] = (model, ckpt)
    return _CACHE[key]


def predict_smiles(smiles: str, ckpt_path: Path = DEFAULT_CKPT_PATH) -> dict:
    smiles = (smiles or "").strip()
    if not smiles:
        raise ValueError("Please enter a SMILES string.")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Invalid SMILES string — RDKit could not parse this molecule.")
    if mol.GetNumBonds() == 0:
        raise ValueError("Molecule must contain at least one bond for graph prediction.")

    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    model, ckpt = load_model(ckpt_path)

    # Node features (19 dims)
    atom_feats = []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        sym_oh = [1.0 if sym == s else 0.0 for s in ATOM_VOCAB]
        sym_oh.append(1.0 if sym not in ATOM_VOCAB else 0.0)

        hyb = atom.GetHybridization()
        hyb_oh = [1.0 if hyb == h else 0.0 for h in HYB_VOCAB]
        hyb_oh.append(1.0 if hyb not in HYB_VOCAB else 0.0)

        is_chiral = 1.0 if atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0
        atom_feats.append(
            sym_oh
            + [
                atom.GetDegree() / 4.0,
                float(atom.GetFormalCharge()),
                atom.GetTotalNumHs() / 4.0,
            ]
            + hyb_oh
            + [
                1.0 if atom.GetIsAromatic() else 0.0,
                1.0 if atom.IsInRing() else 0.0,
                is_chiral,
                atom.GetMass() / 100.0,
            ]
        )

    # Edge features (6 dims, undirected)
    edge_src, edge_dst, edge_feats = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        ef = [1.0 if bt == b else 0.0 for b in BOND_VOCAB] + [
            1.0 if bond.GetIsConjugated() else 0.0,
            1.0 if bond.IsInRing() else 0.0,
        ]
        edge_src.extend([i, j])
        edge_dst.extend([j, i])
        edge_feats.extend([ef, ef])

    # 5 RDKit physicochemical descriptors
    descriptors = {
        "MolWt": float(Descriptors.MolWt(mol)),
        "TPSA": float(Descriptors.TPSA(mol)),
        "MolLogP": float(Descriptors.MolLogP(mol)),
        "NumHDonors": int(Descriptors.NumHDonors(mol)),
        "NumHAcceptors": int(Descriptors.NumHAcceptors(mol)),
    }
    raw_desc = np.array(
        [
            descriptors["MolWt"],
            descriptors["TPSA"],
            descriptors["MolLogP"],
            descriptors["NumHDonors"],
            descriptors["NumHAcceptors"],
        ],
        dtype=np.float32,
    )
    desc_mean = np.array(ckpt["desc_mean"], dtype=np.float32)
    desc_std = np.array(ckpt["desc_std"], dtype=np.float32)
    norm_desc = (raw_desc - desc_mean) / desc_std

    with torch.no_grad():
        x = torch.tensor(atom_feats, dtype=torch.float32)
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
        batch = torch.zeros(x.shape[0], dtype=torch.long)
        desc = torch.tensor(norm_desc, dtype=torch.float32).unsqueeze(0)
        pred_norm = model(x, edge_index, edge_attr, batch, desc).item()
        pampa = float(pred_norm * ckpt["y_std"] + ckpt["y_mean"])

    if pampa >= -5.5:
        category = "High"
    elif pampa >= -6.5:
        category = "Moderate"
    else:
        category = "Low"

    # Crisp 2D SVG rendering
    drawer = rdMolDraw2D.MolDraw2DSVG(520, 340)
    drawer.drawOptions().addStereoAnnotation = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    return {
        "pampa": round(pampa, 3),
        "category": category,
        "canonical_smiles": canonical_smiles,
        "num_atoms": mol.GetNumAtoms(),
        "descriptors": descriptors,
        "svg": svg,
        "model_metrics": ckpt.get("metrics", {}),
    }

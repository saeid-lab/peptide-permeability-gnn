from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from rdkit import Chem
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool

# 1. Reproducibility & paths
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cpu")

split_path = Path("data/processed/peptides_split.csv")
model_dir = Path("models")
fig_dir = Path("figures")
model_dir.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)

# 2. Load shared Murcko scaffold split (same train/val/test as Phase 2 LightGBM baseline)
df = pd.read_csv(split_path)
print(f"Loaded {len(df)} peptides from {split_path}")
print(df["split"].value_counts().to_dict())

# 3. Fit descriptor & target standardization on TRAIN split only (zero data leakage)
desc_cols = ["MolWt", "TPSA", "MolLogP", "NumHDonors", "NumHAcceptors"]
train_mask = df["split"] == "train"
train_desc_raw = df.loc[train_mask, desc_cols].to_numpy(dtype=np.float32)
desc_mean = train_desc_raw.mean(axis=0)
desc_std = np.clip(train_desc_raw.std(axis=0), 1e-8, None)

y_mean = float(df.loc[train_mask, "PAMPA"].mean())
y_std = float(df.loc[train_mask, "PAMPA"].std())

# 4. Convert every SMILES into a PyTorch Geometric Data graph
atom_vocab = ["C", "N", "O", "S", "F", "Cl", "Br"]
hyb_vocab = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
]
bond_vocab = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

t0 = time.time()
train_graphs, val_graphs, test_graphs = [], [], []

for row in df.itertuples(index=False):
    mol = Chem.MolFromSmiles(row.canonical_smiles)

    # Node features (19 dims per atom)
    atom_feats = []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        sym_oh = [1.0 if sym == s else 0.0 for s in atom_vocab]
        sym_oh.append(1.0 if sym not in atom_vocab else 0.0)

        hyb = atom.GetHybridization()
        hyb_oh = [1.0 if hyb == h else 0.0 for h in hyb_vocab]
        hyb_oh.append(1.0 if hyb not in hyb_vocab else 0.0)

        is_chiral = 1.0 if atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0

        feat = (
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
        atom_feats.append(feat)

    # Edge index & edge features (6 dims per directed bond)
    edge_src, edge_dst, edge_feats = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        bt_oh = [1.0 if bt == b else 0.0 for b in bond_vocab]
        ef = bt_oh + [
            1.0 if bond.GetIsConjugated() else 0.0,
            1.0 if bond.IsInRing() else 0.0,
        ]
        edge_src.extend([i, j])
        edge_dst.extend([j, i])
        edge_feats.extend([ef, ef])

    raw_desc = np.array(
        [row.MolWt, row.TPSA, row.MolLogP, row.NumHDonors, row.NumHAcceptors],
        dtype=np.float32,
    )
    norm_desc = (raw_desc - desc_mean) / desc_std

    graph = Data(
        x=torch.tensor(atom_feats, dtype=torch.float32),
        edge_index=torch.tensor([edge_src, edge_dst], dtype=torch.long),
        edge_attr=torch.tensor(edge_feats, dtype=torch.float32),
        desc=torch.tensor(norm_desc, dtype=torch.float32).unsqueeze(0),
        y=torch.tensor([row.PAMPA], dtype=torch.float32),
    )

    if row.split == "train":
        train_graphs.append(graph)
    elif row.split == "val":
        val_graphs.append(graph)
    else:
        test_graphs.append(graph)

print(
    f"Built {len(train_graphs)} train / {len(val_graphs)} val / {len(test_graphs)} test graphs "
    f"in {time.time() - t0:.1f}s (node_dim={train_graphs[0].x.shape[1]}, edge_dim={train_graphs[0].edge_attr.shape[1]})"
)

# 5. PyG DataLoaders
BATCH_SIZE = 64
train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=BATCH_SIZE, shuffle=False)


# 6. Minimal PyTorch GNN model (single nn.Module required by PyTorch)
#    Uses LayerNorm instead of BatchNorm so unseen Murcko scaffolds have zero train/eval stats shift.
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


config = {
    "in_dim": int(train_graphs[0].x.shape[1]),
    "edge_dim": int(train_graphs[0].edge_attr.shape[1]),
    "desc_dim": len(desc_cols),
    "hidden_dim": 64,
    "num_layers": 3,
    "dropout": 0.15,
}

model = PeptideGNN(**config).to(device)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"PeptideGNN initialized with {n_params:,} trainable parameters")

# 7. Training loop with LR scheduling and early stopping on validation RMSE
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)
criterion = nn.MSELoss()

MAX_EPOCHS = 80
PATIENCE = 15
best_val_rmse = float("inf")
best_epoch = 0
best_state = None
no_improve = 0
train_rmse_hist, val_rmse_hist = [], []

t_train = time.time()
for epoch in range(1, MAX_EPOCHS + 1):
    # Train epoch (on standardized y for smooth optimization)
    model.train()
    sq_err_sum, n_seen = 0.0, 0
    for batch in train_loader:
        batch = batch.to(device)
        y_norm = (batch.y - y_mean) / y_std
        optimizer.zero_grad()
        pred_norm = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.desc)
        loss = criterion(pred_norm, y_norm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        pred_raw = pred_norm.detach() * y_std + y_mean
        sq_err_sum += float(((pred_raw - batch.y) ** 2).sum())
        n_seen += batch.y.numel()
    train_rmse = float(np.sqrt(sq_err_sum / n_seen))

    # Validation epoch (un-standardized back to PAMPA scale)
    model.eval()
    val_preds, val_trues = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            pred_norm = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.desc)
            pred_raw = pred_norm * y_std + y_mean
            val_preds.append(pred_raw.cpu().numpy())
            val_trues.append(batch.y.cpu().numpy())
    val_preds = np.concatenate(val_preds)
    val_trues = np.concatenate(val_trues)
    val_rmse = float(root_mean_squared_error(val_trues, val_preds))

    train_rmse_hist.append(train_rmse)
    val_rmse_hist.append(val_rmse)
    scheduler.step(val_rmse)

    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        best_epoch = epoch
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1

    if epoch == 1 or epoch % 5 == 0 or no_improve == 0:
        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:02d}/{MAX_EPOCHS} | train_RMSE={train_rmse:.4f} | val_RMSE={val_rmse:.4f} | lr={lr:.1e}")

    if no_improve >= PATIENCE:
        print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_RMSE={best_val_rmse:.4f})")
        break

print(f"Training finished in {time.time() - t_train:.1f}s (best epoch={best_epoch})")

# 8. Evaluate best checkpoint on Val and held-out Test sets
model.load_state_dict(best_state)
model.eval()

metrics = {}
for split_name, loader in [("val", val_loader), ("test", test_loader)]:
    preds_all, trues_all = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred_norm = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.desc)
            pred_raw = pred_norm * y_std + y_mean
            preds_all.append(pred_raw.cpu().numpy())
            trues_all.append(batch.y.cpu().numpy())
    preds_all = np.concatenate(preds_all)
    trues_all = np.concatenate(trues_all)

    m = {
        "rmse": float(root_mean_squared_error(trues_all, preds_all)),
        "mae": float(mean_absolute_error(trues_all, preds_all)),
        "r2": float(r2_score(trues_all, preds_all)),
        "pearson_r": float(pearsonr(trues_all, preds_all).statistic),
        "spearman_rho": float(spearmanr(trues_all, preds_all).statistic),
    }
    metrics[split_name] = m
    print(
        f"{split_name.upper():4s} | RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} | "
        f"R2={m['r2']:.4f} | Pearson r={m['pearson_r']:.4f} | Spearman rho={m['spearman_rho']:.4f}"
    )
    if split_name == "test":
        test_preds, test_trues = preds_all, trues_all

# 9. Save self-contained checkpoint for Phase 4 (CI/CD) & Phase 5 (Cloud Run web app)
ckpt_path = model_dir / "gnn_best.pt"
torch.save(
    {
        "model_state_dict": best_state,
        "config": config,
        "desc_cols": desc_cols,
        "desc_mean": desc_mean.tolist(),
        "desc_std": desc_std.tolist(),
        "y_mean": y_mean,
        "y_std": y_std,
        "best_epoch": best_epoch,
        "metrics": metrics,
    },
    ckpt_path,
)
print(f"\nSaved best checkpoint to: {ckpt_path}")

# 10. Save training curve plot
fig, ax = plt.subplots(figsize=(7, 4.5))
epochs_range = range(1, len(train_rmse_hist) + 1)
ax.plot(epochs_range, train_rmse_hist, label="Train RMSE", linewidth=2)
ax.plot(epochs_range, val_rmse_hist, label="Val RMSE", linewidth=2)
ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
ax.set_xlabel("Epoch")
ax.set_ylabel("RMSE (log Papp)")
ax.set_title("PeptideGNN (GINEConv) Training Curve")
ax.legend()
plt.tight_layout()
plt.savefig(fig_dir / "gnn_training_curve.png", dpi=150)
plt.close(fig)

# 11. Save Test Parity Plot
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(test_trues, test_preds, alpha=0.4, s=18, color="#2f855a")
lims = [min(test_trues.min(), test_preds.min()) - 0.2, max(test_trues.max(), test_preds.max()) + 0.2]
ax.plot(lims, lims, "--", color="crimson", linewidth=1.5, label="Ideal (y = x)")
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("True PAMPA (log Papp)")
ax.set_ylabel("Predicted PAMPA (log Papp)")
ax.set_title(
    f"PeptideGNN (GINEConv, Scaffold Test)\n"
    f"RMSE = {metrics['test']['rmse']:.3f} | R² = {metrics['test']['r2']:.3f} | r = {metrics['test']['pearson_r']:.3f}"
)
ax.legend()
plt.tight_layout()
plt.savefig(fig_dir / "gnn_parity.png", dpi=150)
plt.close(fig)

print(f"Saved plots to: {fig_dir / 'gnn_training_curve.png'} and {fig_dir / 'gnn_parity.png'}")

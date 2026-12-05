from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
import lightgbm as lgb

# 1. Paths
data_path = Path("data/processed/peptides_clean.csv")
split_path = Path("data/processed/peptides_split.csv")
fig_dir = Path("figures")
fig_dir.mkdir(parents=True, exist_ok=True)

# 2. Load cleaned dataset
df = pd.read_csv(data_path)
print(f"Loaded {len(df)} unique peptides from {data_path}")

# 3. Compute Murcko scaffold for each peptide
#    (Groups peptides sharing the same core macrocycle backbone together)
scaffolds = []
for smi in df["canonical_smiles"]:
    mol = Chem.MolFromSmiles(smi)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    scaffolds.append(scaf)
df["scaffold"] = scaffolds

# 4. Standard MoleculeNet 80 / 10 / 10 Murcko scaffold split (zero scaffold overlap)
#    Group indices by scaffold, sort groups largest -> smallest, and fill train -> val -> test
scaffold_groups = {}
for idx, scaf in enumerate(df["scaffold"]):
    scaffold_groups.setdefault(scaf, []).append(idx)

sorted_groups = sorted(scaffold_groups.values(), key=len, reverse=True)
n_total = len(df)
train_cutoff = int(0.80 * n_total)
val_cutoff = int(0.90 * n_total)

train_idx, val_idx, test_idx = [], [], []
for group in sorted_groups:
    if len(train_idx) + len(group) <= train_cutoff:
        train_idx.extend(group)
    elif len(train_idx) + len(val_idx) + len(group) <= val_cutoff:
        val_idx.extend(group)
    else:
        test_idx.extend(group)

df["split"] = "test"
df.iloc[train_idx, df.columns.get_loc("split")] = "train"
df.iloc[val_idx, df.columns.get_loc("split")] = "val"

# Verify zero scaffold overlap between train, val, and test
train_scafs = set(df.loc[df["split"] == "train", "scaffold"])
val_scafs = set(df.loc[df["split"] == "val", "scaffold"])
test_scafs = set(df.loc[df["split"] == "test", "scaffold"])
assert len(train_scafs & val_scafs) == 0, "Scaffold leak between train and val!"
assert len(train_scafs & test_scafs) == 0, "Scaffold leak between train and test!"
assert len(val_scafs & test_scafs) == 0, "Scaffold leak between val and test!"

# Save shared split so Phase 3 (PyG GNN) uses the exact same train/val/test sets
df.to_csv(split_path, index=False)
print("\nSaved shared scaffold split to:", split_path)
print(df["split"].value_counts())

# 5. Build tabular features: 2048-bit Morgan fingerprint (radius=2) + 5 RDKit descriptors
morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp_list = []
for smi in df["canonical_smiles"]:
    mol = Chem.MolFromSmiles(smi)
    fp_list.append(morgan_gen.GetFingerprintAsNumPy(mol))

X_fp = np.vstack(fp_list).astype(np.float32)
desc_cols = ["MolWt", "TPSA", "MolLogP", "NumHDonors", "NumHAcceptors"]
X_desc = df[desc_cols].to_numpy(dtype=np.float32)
X = np.hstack([X_fp, X_desc])
y = df["PAMPA"].to_numpy(dtype=np.float32)

train_mask = (df["split"] == "train").to_numpy()
val_mask = (df["split"] == "val").to_numpy()
test_mask = (df["split"] == "test").to_numpy()

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]
print(f"\nFeature matrix shape: {X.shape} (train={len(y_train)}, val={len(y_val)}, test={len(y_test)})")

# 6. Train LightGBM baseline with early stopping on validation set
model = lgb.LGBMRegressor(
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=31,
    subsample_for_bin=50000,
    colsample_bytree=0.7,
    subsample=0.8,
    random_state=42,
    n_jobs=-1,
    verbosity=-1,
)
model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
)
print(f"Best iteration: {model.best_iteration_}")

# 7. Evaluate on validation and held-out test sets
for name, X_eval, y_eval in [("Val", X_val, y_val), ("Test", X_test, y_test)]:
    preds = model.predict(X_eval)
    rmse = root_mean_squared_error(y_eval, preds)
    mae = mean_absolute_error(y_eval, preds)
    r2 = r2_score(y_eval, preds)
    r_pearson = pearsonr(y_eval, preds).statistic
    r_spearman = spearmanr(y_eval, preds).statistic
    print(
        f"{name:4s} | RMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f} | "
        f"Pearson r={r_pearson:.4f} | Spearman rho={r_spearman:.4f}"
    )

# 8. Save Test Parity Plot (Predicted vs True PAMPA)
test_preds = model.predict(X_test)
test_rmse = root_mean_squared_error(y_test, test_preds)
test_r2 = r2_score(y_test, test_preds)

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(y_test, test_preds, alpha=0.4, s=18, color="#2b6cb0")
lims = [min(y_test.min(), test_preds.min()) - 0.2, max(y_test.max(), test_preds.max()) + 0.2]
ax.plot(lims, lims, "--", color="crimson", linewidth=1.5, label="Ideal (y = x)")
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("True PAMPA (log Papp)")
ax.set_ylabel("Predicted PAMPA (log Papp)")
ax.set_title(f"LightGBM Baseline (Scaffold Test)\nRMSE = {test_rmse:.3f} | R² = {test_r2:.3f}")
ax.legend()
plt.tight_layout()
plt.savefig(fig_dir / "baseline_parity.png", dpi=150)
plt.close(fig)
print(f"\nSaved parity plot to: {fig_dir / 'baseline_parity.png'}")

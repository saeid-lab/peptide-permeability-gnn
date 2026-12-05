from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Scaffolds import MurckoScaffold

# 1. Paths
data_path = Path("data/processed/peptides_clean.csv")
fig_dir = Path("figures")
fig_dir.mkdir(parents=True, exist_ok=True)

# 2. Load cleaned dataset and inspect basics
df = pd.read_csv(data_path)
print(f"Shape: {df.shape}")
print("\nMissing values per column:")
print(df.isna().sum())

print("\nPAMPA summary:")
print(df["PAMPA"].describe())

print("\nMolecule_Shape counts:")
print(df["Molecule_Shape"].value_counts().to_dict())

print(
    f"\nMonomer_Length min/median/max: "
    f"{df['Monomer_Length'].min()} / {df['Monomer_Length'].median()} / {df['Monomer_Length'].max()}"
)

# 3. Inspect Murcko scaffolds (shows why scaffold split prevents leakage)
scaffolds = []
for smi in df["canonical_smiles"]:
    mol = Chem.MolFromSmiles(smi)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    scaffolds.append(scaf)

df["scaffold"] = scaffolds
scaf_counts = df["scaffold"].value_counts()
print(f"\nUnique Murcko scaffolds: {len(scaf_counts)} / {len(df)} peptides")
print("Top 5 largest scaffold group sizes:", scaf_counts.head(5).tolist())
print(f"Top 3 scaffolds alone cover {scaf_counts.head(3).sum()} peptides ({scaf_counts.head(3).sum() / len(df) * 100:.1f}%)")

# 4. Descriptor correlations with PAMPA
num_cols = ["PAMPA", "Monomer_Length", "MolWt", "TPSA", "MolLogP", "NumHDonors", "NumHAcceptors"]
corr = df[num_cols].corr()
print("\nPearson correlation with PAMPA:")
print(corr["PAMPA"].sort_values(ascending=False).round(3))

# 5. Plot 1: PAMPA distribution & Circle vs Lariat comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.histplot(df["PAMPA"], bins=40, kde=True, ax=axes[0], color="#2b6cb0")
axes[0].set_title("PAMPA Permeability Distribution (n = 6,958)")
axes[0].set_xlabel("PAMPA (log Papp)")

sns.boxplot(data=df, x="Molecule_Shape", y="PAMPA", ax=axes[1], palette="Set2", hue="Molecule_Shape", legend=False)
axes[1].set_title("PAMPA by Molecule Shape")
axes[1].set_xlabel("Molecule Shape")
axes[1].set_ylabel("PAMPA (log Papp)")

plt.tight_layout()
plt.savefig(fig_dir / "eda_pampa_distribution.png", dpi=150)
plt.close(fig)

# 6. Plot 2: Correlation heatmap + PAMPA vs TPSA / MolLogP
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Descriptor Correlations")

sns.scatterplot(data=df, x="TPSA", y="PAMPA", alpha=0.25, s=12, ax=axes[1], color="#2b6cb0")
axes[1].set_title("PAMPA vs TPSA")

sns.scatterplot(data=df, x="MolLogP", y="PAMPA", alpha=0.25, s=12, ax=axes[2], color="#2f855a")
axes[2].set_title("PAMPA vs MolLogP")

plt.tight_layout()
plt.savefig(fig_dir / "eda_correlations.png", dpi=150)
plt.close(fig)

# 7. Plot 3: 2D structures of 3 highest- and 3 lowest-permeability peptides
top3 = df.nlargest(3, "PAMPA")
bot3 = df.nsmallest(3, "PAMPA")
sample_df = pd.concat([top3, bot3], ignore_index=True)

mols = [Chem.MolFromSmiles(s) for s in sample_df["canonical_smiles"]]
legends = [
    f"ID {row.Structurally_Unique_ID} | PAMPA={row.PAMPA:.2f} | {row.Molecule_Shape}"
    for row in sample_df.itertuples()
]
img = Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(350, 300), legends=legends)
img.save(fig_dir / "eda_sample_peptides.png")

print(f"\nSaved EDA plots to: {fig_dir}/")

from pathlib import Path
import pandas as pd
from rdkit import Chem

# 1. File paths
raw_path = Path("data/raw/CycPeptMPDB_Peptide_All.csv")
out_path = Path("data/processed/peptides_clean.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)

# 2. Define the 10 essential columns to keep (skip 237 unnecessary columns on load)
keep_cols = [
    "Structurally_Unique_ID",
    "SMILES",
    "PAMPA",
    "Molecule_Shape",
    "Monomer_Length",
    "MolWt",
    "TPSA",
    "MolLogP",
    "NumHDonors",
    "NumHAcceptors",
]

# 3. Load raw CycPeptMPDB dataset (utf-8-sig removes the BOM on the first column)
df = pd.read_csv(raw_path, usecols=keep_cols, encoding="utf-8-sig")
print(f"Loaded raw rows: {len(df)} (selected {len(keep_cols)} columns)")

# 4. Keep valid PAMPA measurements and drop below-detection-limit rows (<= -10.0)
df["PAMPA"] = pd.to_numeric(df["PAMPA"], errors="coerce")
df = df.dropna(subset=["SMILES", "PAMPA"])
df = df[df["PAMPA"] > -10.0].copy()
print(f"After PAMPA filter (> -10.0): {len(df)} rows")

# 5. Validate every SMILES with RDKit and generate canonical SMILES
canonical_list = []
for smi in df["SMILES"]:
    mol = Chem.MolFromSmiles(str(smi))
    if mol is not None:
        canonical_list.append(Chem.MolToSmiles(mol, canonical=True))
    else:
        canonical_list.append(None)

df["canonical_smiles"] = canonical_list
df = df.dropna(subset=["canonical_smiles"]).copy()
print(f"After RDKit SMILES validation: {len(df)} rows")

# 6. Deduplicate by canonical_smiles (average PAMPA for repeated molecules)
df = df.groupby("canonical_smiles", as_index=False).agg(
    Structurally_Unique_ID=("Structurally_Unique_ID", "first"),
    SMILES=("SMILES", "first"),
    PAMPA=("PAMPA", "mean"),
    Molecule_Shape=("Molecule_Shape", "first"),
    Monomer_Length=("Monomer_Length", "first"),
    MolWt=("MolWt", "first"),
    TPSA=("TPSA", "first"),
    MolLogP=("MolLogP", "first"),
    NumHDonors=("NumHDonors", "first"),
    NumHAcceptors=("NumHAcceptors", "first"),
)
print(f"After deduplication: {len(df)} unique peptides")

# 7. Save clean dataset
df.to_csv(out_path, index=False)
print(f"Saved clean dataset to: {out_path} (shape={df.shape})")
print("\nPAMPA summary:")
print(df["PAMPA"].describe())
print("\nFirst 5 rows:")
print(df[["Structurally_Unique_ID", "PAMPA", "Molecule_Shape", "Monomer_Length", "MolWt", "TPSA"]].head())

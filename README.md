# 🧬 Cyclic Peptide PAMPA Permeability Predictor (PyTorch Geometric)

[![CI](https://github.com/saeid-lab/peptide-permeability-gnn/actions/workflows/ci.yml/badge.svg)](https://github.com/saeid-lab/peptide-permeability-gnn/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Google%20Cloud%20Run-4285F4?logo=googlecloud&logoColor=white)](https://peptide-permeability-gnn-288557315780.europe-west1.run.app)

**🚀 Try it live:** [https://peptide-permeability-gnn-288557315780.europe-west1.run.app](https://peptide-permeability-gnn-288557315780.europe-west1.run.app)

End-to-end molecular machine learning product predicting **cyclic peptide membrane permeability (PAMPA $\log P_{\text{app}}$)** directly from SMILES using a **PyTorch Geometric (`GINEConv`) Graph Neural Network**, benchmarked against a **LightGBM** fingerprint baseline on a leak-free **Murcko scaffold split**, containerized with **Docker**, tested with **GitHub Actions CI/CD**, and deployed via **Streamlit** on **Google Cloud Run**.

> **Data provenance:** Trained exclusively on the **100% public [CycPeptMPDB](https://cycpeptmpdb.com/)** dataset (`6,958` deduplicated cyclic peptides with valid PAMPA measurements `> -10.0`).

---

## Results (Held-Out Unseen Murcko Scaffolds, `n = 696`)

The dataset contains `6,958` unique cyclic peptides across `1,099` Murcko scaffolds (the top 3 macrocycle scaffolds alone cover 33.4% of the dataset). To prevent chemical data leakage, both models were evaluated on the **exact same deterministic MoleculeNet 80/10/10 Murcko scaffold split** (`5,566 train / 696 val / 696 test`, zero scaffold overlap):

| Model | Val RMSE | Val $R^2$ | Test RMSE | Test MAE | Test $R^2$ | Test Pearson $r$ | Test Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM Baseline** (Morgan 2048-bit FP + 5 RDKit desc) | `0.6040` | `0.6109` | `0.7325` | `0.5601` | `0.5486` | `0.7453` | `0.7112` |
| **PeptideGNN** (3-layer `GINEConv` + `LayerNorm`, `48K` params) | `0.6193` | `0.5909` | `0.7503` | `0.5612` | `0.5264` | `0.7334` | `0.7049` |

**Key Takeaways:**
- Replacing `BatchNorm1d` with **`LayerNorm`** and standardizing targets on the training split eliminated running-statistics shift across unseen macrocycle scaffolds (lifting Test $R^2$ from `-0.19` to `+0.53`).
- On `<10k` cyclic peptides with strict unseen-scaffold splits, a compact 2D GNN matches tree-based fingerprints closely; breaking past the 2D ceiling (`R² ~ 0.55–0.60`) requires 3D conformer ensembles capturing chameleonic intramolecular hydrogen bonding (IMHBs).

<p align="center">
  <img src="figures/gnn_parity.png" width="44%" alt="PeptideGNN Scaffold Test Parity Plot" />
  <img src="figures/gnn_training_curve.png" width="52%" alt="PeptideGNN Training Curve" />
</p>

---

## Molecular Graph Representation & Features

Every input peptide **SMILES** is parsed with [RDKit](https://www.rdkit.org/docs/) into a PyTorch Geometric molecular graph (`Data(x, edge_index, edge_attr, desc)`).

- **Message passing** runs over the **19-dim atom (node)** and **6-dim bond (edge)** features through 3 residual `GINEConv` + `LayerNorm` layers (`hidden_dim = 64`).
- **Graph-level fusion (post-pooling):** `global_mean_pool` (64 dims) and `global_max_pool` (64 dims) summarize all atoms into a single **128-dim** graph embedding. The **5 standardized global molecular descriptors** are concatenated **once per molecule after pooling** (`128 + 5 = 133` dims) right before the final 2-layer MLP head (`133 → 64 → 1`) — they are *not* duplicated onto individual atoms.

### 1. Atom (Node) Features — `19` dims per heavy atom

| Feature | Description | Dims | Encoding / RDKit API |
|---|---|---:|---|
| **Atom type** | Chemical element identity | 8 | One-hot (`C, N, O, S, F, Cl, Br, other`) via [`Atom.GetSymbol()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.GetSymbol) |
| **Degree** | Number of directly bonded heavy-atom neighbors (local branching / connectivity) | 1 | Scaled `degree / 4.0` via [`Atom.GetDegree()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.GetDegree) |
| **Formal charge** | Net integer electrostatic charge assigned to the atom | 1 | Scalar via [`Atom.GetFormalCharge()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.GetFormalCharge) |
| **Total H count** | Total implicit + explicit hydrogens attached (distinguishes free amide `N–H` donors from `N`-methylated amides) | 1 | Scaled `num_H / 4.0` via [`Atom.GetTotalNumHs()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.GetTotalNumHs) |
| **Hybridization** | Orbital hybridization geometry (`sp`, `sp²`, `sp³`, or other) | 4 | One-hot via [`Atom.GetHybridization()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.GetHybridization) |
| **Is aromatic** | Whether the atom belongs to an aromatic ring system (e.g., Phe, Tyr, Trp side chains) | 1 | Binary (`0`/`1`) via [`Atom.GetIsAromatic()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.GetIsAromatic) |
| **Is in ring** | Whether the atom is part of any ring (macrocycle backbone or cyclic side chain) | 1 | Binary (`0`/`1`) via [`Atom.IsInRing()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.IsInRing) |
| **Is chiral** | Whether a tetrahedral stereocenter is specified (captures D- vs. L-amino acid centers) | 1 | Binary (`0`/`1`) via [`Atom.GetChiralTag()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.GetChiralTag) |
| **Atomic mass** | Atomic weight in Daltons | 1 | Scaled `mass / 100.0` via [`Atom.GetMass()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Atom.GetMass) |

### 2. Bond (Edge) Features — `6` dims per directed bond
*(Each covalent bond is added in both directions `i → j` and `j → i` for undirected message passing.)*

| Feature | Description | Dims | Encoding / RDKit API |
|---|---|---:|---|
| **Bond type** | Covalent bond order (`SINGLE`, `DOUBLE`, `TRIPLE`, `AROMATIC`) | 4 | One-hot via [`Bond.GetBondType()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Bond.GetBondType) |
| **Is conjugated** | Whether electrons are delocalized across adjacent bonds (captures peptide amide resonance) | 1 | Binary (`0`/`1`) via [`Bond.GetIsConjugated()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Bond.GetIsConjugated) |
| **Is in ring** | Whether the bond forms part of a ring (macrocycle backbone or cyclic side chain) | 1 | Binary (`0`/`1`) via [`Bond.IsInRing()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdchem.html#rdkit.Chem.rdchem.Bond.IsInRing) |

### 3. Global Molecular Descriptors — `5` dims per peptide (concatenated after pooling)
*(Standardized using the **training split only**; `mean` and `std` are stored inside `models/gnn_best.pt`.)*

| Feature | Description | Dims | RDKit API |
|---|---|---:|---|
| **MolWt** | Average molecular weight (Da) — key size descriptor for beyond-Rule-of-5 macrocycles | 1 | [`Descriptors.MolWt()`](https://www.rdkit.org/docs/source/rdkit.Chem.Descriptors.html#rdkit.Chem.Descriptors.MolWt) |
| **TPSA** | Topological Polar Surface Area (Å²) — major driver of passive membrane permeability | 1 | [`Descriptors.TPSA()`](https://www.rdkit.org/docs/source/rdkit.Chem.rdMolDescriptors.html#rdkit.Chem.rdMolDescriptors.CalcTPSA) |
| **MolLogP** | Wildman–Crippen octanol–water partition coefficient (cLogP, lipophilicity) | 1 | [`Descriptors.MolLogP()`](https://www.rdkit.org/docs/source/rdkit.Chem.Crippen.html#rdkit.Chem.Crippen.MolLogP) |
| **NumHDonors** | Count of hydrogen-bond donors (`-OH`, `-NH`) — critical for desolvation penalty | 1 | [`Descriptors.NumHDonors()`](https://www.rdkit.org/docs/source/rdkit.Chem.Lipinski.html#rdkit.Chem.Lipinski.NumHDonors) |
| **NumHAcceptors** | Count of hydrogen-bond acceptors (polar `N`, `O` atoms) | 1 | [`Descriptors.NumHAcceptors()`](https://www.rdkit.org/docs/source/rdkit.Chem.Lipinski.html#rdkit.Chem.Lipinski.NumHAcceptors) |

---

## Project Structure

```text
├── 01_dataset.py              # Clean raw CycPeptMPDB CSV -> 6,958 unique peptides
├── 02_EDA.py                  # Dataset & Murcko scaffold inspection + EDA plots
├── 03_baseline.py             # 80/10/10 Murcko scaffold split + LightGBM baseline
├── 04_train_gnn.py            # PyG GINEConv + LayerNorm training -> models/gnn_best.pt
├── app/
│   ├── predictor.py           # Self-contained SMILES -> PyG inference + RDKit 2D SVG
│   ├── app.py                 # Interactive Streamlit web interface
│   └── requirements.txt       # Minimal CPU runtime dependencies
├── models/gnn_best.pt         # Trained PeptideGNN checkpoint (201 KB)
├── tests/test_predictor.py    # Automated pytest inference smoke tests
├── Dockerfile                 # Lean python:3.12-slim Cloud Run container
├── .github/workflows/
│   ├── ci.yml                 # Automated pytest + Docker build on push/PR
│   └── deploy.yml             # One-click GitHub Actions deploy to Cloud Run
└── setup_gnn_env.sh           # Reproducible local CPU-only Conda environment script
```

---

## Run Locally

### Option 1: Docker (Recommended — matches Cloud Run)
```bash
docker build -t peptide-permeability-gnn .
docker run -p 8080:8080 peptide-permeability-gnn
# Open http://localhost:8080
```

### Option 2: Conda Environment
```bash
bash setup_gnn_env.sh
conda activate gnn
pip install streamlit pytest
streamlit run app/app.py
```

---

## Deploy to Google Cloud Run (Isolated GCP Project)

Deploying from source activates only 3 APIs (`run.googleapis.com`, `cloudbuild.googleapis.com`, `artifactregistry.googleapis.com`) and scales to zero when idle:

```bash
# 1. (Optional) Create an isolated project linked to your billing account
gcloud projects create peptide-gnn-app --name="Peptide Permeability GNN"
gcloud config set project peptide-gnn-app

# 2. Deploy straight from this repo (builds Dockerfile & gives you an HTTPS URL)
gcloud run deploy peptide-permeability-gnn \
  --source . \
  --region europe-west1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --min-instances 0
```

---

## Author
**Saeid Ekrami, PhD** — Computational Chemistry, Machine Learning & Scientific MLOps
- GitHub: [github.com/saeid-lab](https://github.com/saeid-lab)
- LinkedIn: [linkedin.com/in/saeid-ekrami](https://linkedin.com/in/saeid-ekrami)

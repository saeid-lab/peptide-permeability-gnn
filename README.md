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

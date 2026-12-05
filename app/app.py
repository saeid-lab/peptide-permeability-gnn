from pathlib import Path
import sys
import streamlit as st

# Import sibling predictor module directly (avoids `app.py` shadowing `app/` package)
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from predictor import predict_smiles

st.set_page_config(
    page_title="Cyclic Peptide Permeability Predictor (GNN)",
    page_icon="🧬",
    layout="wide",
)

# Subtle custom CSS for a clean, modern scientific look
st.markdown(
    """
    <style>
    .pred-card {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(43, 108, 176, 0.08), rgba(47, 133, 90, 0.08));
        margin-bottom: 1rem;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.75rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .badge-high { background: #2f855a; color: white; }
    .badge-mod  { background: #d69e2e; color: white; }
    .badge-low  { background: #c53030; color: white; }
    .svg-box {
        background: white;
        border-radius: 12px;
        padding: 0.75rem;
        border: 1px solid rgba(128, 128, 128, 0.2);
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Cyclosporine A (Classic Macrocycle)": {
        "smiles": "C/C=C/C[C@@H](C)[C@@H](O)[C@H]1C(=O)N[C@@H](CC)C(=O)N(C)CC(=O)N(C)[C@@H](CC(C)C)C(=O)N[C@@H](C(C)C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N[C@@H](C)C(=O)N[C@H](C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N(C)[C@@H](C(C)C)C(=O)N1C",
        "note": "Measured PAMPA in CycPeptMPDB: -6.6 to -5.0",
    },
    "High-Permeability Test Peptide (ID 632)": {
        "smiles": "CC[C@H](C)[C@@H]1NC(=O)[C@H](CC(C)C)N(C)C(=O)CN(C)C(=O)[C@H]([C@@H](C)O)NC(=O)[C@H](C)N(C)C(=O)C[C@@H](C(=O)N[C@@H](C)C(=O)N2CCCCC2)NC(=O)[C@H](CC(C)C)N(C)C(=O)[C@H](Cc2ccccc2)N(C)C(=O)[C@H](CC(C)C)N(C)C1=O",
        "note": "Held-out unseen scaffold test set | Measured PAMPA: -4.15",
    },
    "Low-Permeability Test Peptide (ID 1366)": {
        "smiles": "CCCC[C@@H]1NC(=O)[C@H](CC(C)C)N(C)C(=O)CN(Cc2ccccc2)C(=O)[C@H](Cc2ccc3ccccc3c2)NC(=O)CN(Cc2ccc(Cl)cc2)C(=O)[C@H]2CCCN2C1=O",
        "note": "Held-out unseen scaffold test set | Measured PAMPA: -9.46",
    },
}

if "smiles_input" not in st.session_state:
    st.session_state["smiles_input"] = PRESETS["Cyclosporine A (Classic Macrocycle)"]["smiles"]
    st.session_state["preset_note"] = PRESETS["Cyclosporine A (Classic Macrocycle)"]["note"]

st.title("🧬 Cyclic Peptide PAMPA Permeability Predictor")
st.caption(
    "PyTorch Geometric (`GINEConv`) trained on 6,958 public cyclic peptides from **CycPeptMPDB** "
    "with a leak-free Murcko scaffold split | Built by **Saeid Ekrami, PhD**"
)

tab_predict, tab_model = st.tabs(["🔬 Predict Permeability", "📊 Model & Benchmarks"])

with tab_predict:
    st.markdown("**Quick examples** (click to load):")
    btn_cols = st.columns(len(PRESETS))
    for col, (label, info) in zip(btn_cols, PRESETS.items()):
        if col.button(label, width="stretch"):
            st.session_state["smiles_input"] = info["smiles"]
            st.session_state["preset_note"] = info["note"]

    smiles = st.text_area(
        "Cyclic Peptide SMILES",
        key="smiles_input",
        height=95,
        placeholder="Paste any cyclic peptide SMILES string here...",
    )
    if st.session_state.get("preset_note"):
        st.caption(f"ℹ️ {st.session_state['preset_note']}")

    if st.button("Predict PAMPA Permeability", type="primary"):
        st.session_state["preset_note"] = ""

    if smiles.strip():
        try:
            res = predict_smiles(smiles)
            pampa = res["pampa"]
            cat = res["category"]
            badge_cls = "badge-high" if cat == "High" else ("badge-mod" if cat == "Moderate" else "badge-low")

            col_left, col_right = st.columns([1.05, 1.15], gap="large")

            with col_left:
                st.markdown(
                    f"""
                    <div class="pred-card">
                        <div style="font-size:0.9rem; opacity:0.8;">Predicted PAMPA Permeability (log P<sub>app</sub>)</div>
                        <div style="font-size:2.6rem; font-weight:700; margin:0.25rem 0;">{pampa:.2f}</div>
                        <span class="badge {badge_cls}">{cat} Permeability</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Visual scale from -9.5 (low) to -3.9 (high)
                norm_pos = min(max((pampa - (-9.5)) / (-3.9 - (-9.5)), 0.0), 1.0)
                st.progress(norm_pos, text="Scale: -9.5 (Low)  ←→  -3.9 (High)")

                st.subheader("Physicochemical Descriptors")
                d = res["descriptors"]
                m1, m2, m3 = st.columns(3)
                m1.metric("MolWt (Da)", f"{d['MolWt']:.1f}")
                m2.metric("TPSA (Å²)", f"{d['TPSA']:.1f}")
                m3.metric("cLogP", f"{d['MolLogP']:.2f}")

                m4, m5, m6 = st.columns(3)
                m4.metric("H-Bond Donors", d["NumHDonors"])
                m5.metric("H-Bond Acceptors", d["NumHAcceptors"])
                m6.metric("Heavy Atoms", res["num_atoms"])

                with st.expander("Canonical SMILES"):
                    st.code(res["canonical_smiles"], language="text")

            with col_right:
                st.subheader("2D Molecular Structure")
                st.markdown(f'<div class="svg-box">{res["svg"]}</div>', unsafe_allow_html=True)

        except ValueError as err:
            st.error(str(err))

with tab_model:
    st.subheader("Model Performance (Held-Out Unseen Murcko Scaffolds, n = 696)")
    st.markdown(
        """
        Both models were evaluated on the **exact same 80/10/10 Murcko scaffold split** (`5,566` train / `696` val / `696` test, zero scaffold overlap across `1,099` unique scaffolds) from the public **CycPeptMPDB** dataset:

        | Model | Val RMSE | Val R² | Test RMSE | Test MAE | Test R² | Test Pearson r | Test Spearman ρ |
        |---|---:|---:|---:|---:|---:|---:|---:|
        | **LightGBM Baseline** (Morgan 2048 + 5 desc) | `0.6040` | `0.6109` | `0.7325` | `0.5601` | `0.5486` | `0.7453` | `0.7112` |
        | **PeptideGNN** (`GINEConv` + `LayerNorm`, 48K params) | `0.6193` | `0.5909` | `0.7503` | `0.5612` | `0.5264` | `0.7334` | `0.7049` |

        **Scientific Note:** On ~5.5k molecules with strict unseen-scaffold splits, a compact 2D `GINEConv` matches tree-based fingerprints closely. Breaking past `R² ~ 0.55–0.60` for cyclic peptides typically requires 3D conformer ensembles capturing chameleonic intramolecular hydrogen bonding (IMHBs) and solvent-dependent 3D PSA.
        """
    )

    fig_col1, fig_col2 = st.columns(2)
    parity_path = ROOT_DIR / "figures" / "gnn_parity.png"
    curve_path = ROOT_DIR / "figures" / "gnn_training_curve.png"
    if parity_path.exists():
        fig_col1.image(str(parity_path), caption="PeptideGNN Held-Out Scaffold Test Parity Plot", width="stretch")
    if curve_path.exists():
        fig_col2.image(str(curve_path), caption="PeptideGNN Training & Validation RMSE Curve", width="stretch")

    st.markdown("---")
    st.markdown(
        "Source code & CI/CD: [github.com/saeid-lab/peptide-permeability-gnn](https://github.com/saeid-lab/peptide-permeability-gnn) "
        "| Data: Public CycPeptMPDB (PAMPA assay)"
    )

import math
from pathlib import Path
import pytest
from app.predictor import predict_smiles

CYCLOSPORINE_A = (
    "C/C=C/C[C@@H](C)[C@@H](O)[C@H]1C(=O)N[C@@H](CC)C(=O)N(C)CC(=O)"
    "N(C)[C@@H](CC(C)C)C(=O)N[C@@H](C(C)C)C(=O)N(C)[C@@H](CC(C)C)C(=O)"
    "N[C@@H](C)C(=O)N[C@H](C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N(C)[C@@H](CC(C)C)"
    "C(=O)N(C)[C@@H](C(C)C)C(=O)N1C"
)
CYCLIC_TETRAPEPTIDE = "CC1NC(=O)CNC(=O)C(C)NC(=O)CNC1=O"


def test_predict_cyclosporine_a():
    res = predict_smiles(CYCLOSPORINE_A)
    assert math.isfinite(res["pampa"])
    assert -10.0 < res["pampa"] < -3.0
    assert res["category"] in {"High", "Moderate", "Low"}
    assert "<svg" in res["svg"]
    for key in ["MolWt", "TPSA", "MolLogP", "NumHDonors", "NumHAcceptors"]:
        assert key in res["descriptors"]


def test_predict_small_cyclic_peptide():
    res = predict_smiles(CYCLIC_TETRAPEPTIDE)
    assert math.isfinite(res["pampa"])
    assert -10.0 < res["pampa"] < -3.0
    assert res["num_atoms"] == 18


def test_invalid_smiles_raises():
    with pytest.raises(ValueError):
        predict_smiles("NOT_A_VALID_SMILES_123")


def test_empty_smiles_raises():
    with pytest.raises(ValueError):
        predict_smiles("   ")


def test_streamlit_app_renders_cleanly():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not at.exception
    assert len(at.title) == 1

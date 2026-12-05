#!/usr/bin/env bash
set -euo pipefail

# Reproducible setup script for the CPU-only PyTorch Geometric + Peptide ML environment.
# Usage:
#   bash setup_gnn_env.sh          # creates conda env named "gnn"
#   bash setup_gnn_env.sh my_env   # creates conda env with a custom name

ENV_NAME="${1:-gnn}"

if ! command -v conda >/dev/null 2>&1; then
    echo "Error: 'conda' was not found in PATH. Please install Miniconda/Anaconda first." >&2
    exit 1
fi

echo "==> Creating Conda environment '${ENV_NAME}' (Python 3.14 + Conda packages)..."
conda create -y -n "${ENV_NAME}" -c conda-forge \
    python=3.14 \
    jupyterlab \
    ipykernel \
    ipywidgets \
    charset-normalizer \
    matplotlib \
    seaborn \
    scikit-learn \
    pandas \
    rdkit \
    optuna \
    tensorboard \
    lightgbm \
    xgboost

echo "==> Installing CPU-only PyTorch (2.12.1+cpu)..."
conda run --no-capture-output -n "${ENV_NAME}" \
    python -m pip install "torch==2.12.1" torchvision \
    --index-url https://download.pytorch.org/whl/cpu

echo "==> Installing PyTorch Geometric (2.8.1) and prebuilt CPU C++ extensions..."
conda run --no-capture-output -n "${ENV_NAME}" \
    python -m pip install "torch_geometric==2.8.1"

conda run --no-capture-output -n "${ENV_NAME}" \
    python -m pip install --only-binary=:all: \
    "pyg_lib==0.9.0" "torch_scatter==2.1.2" "torch_sparse==0.6.18" \
    -f https://data.pyg.org/whl/torch-2.12.0+cpu.html

echo "==> Installing remaining pip packages (torchmetrics, py3Dmol)..."
conda run --no-capture-output -n "${ENV_NAME}" \
    python -m pip install "torchmetrics==1.9.0" "py3Dmol==3.0.0"

echo "==> Verifying installation..."
conda run --no-capture-output -n "${ENV_NAME}" python -m pip check
conda run --no-capture-output -n "${ENV_NAME}" python -c "
import torch, torch_geometric, pyg_lib, torch_scatter, torch_sparse
import rdkit, py3Dmol, seaborn, optuna, tensorboard, lightgbm, xgboost, torchmetrics
import jupyterlab, ipykernel, ipywidgets, matplotlib, sklearn, pandas

assert torch.__version__.startswith('2.12.') and '+cpu' in torch.__version__, f'Unexpected torch: {torch.__version__}'
assert torch_geometric.__version__ == '2.8.1', f'Unexpected PyG: {torch_geometric.__version__}'

# Verify C++ extension ABI compatibility at runtime
out = torch_scatter.scatter_add(torch.tensor([1.0, 2.0]), torch.tensor([0, 0]))
assert out.item() == 3.0

print('All packages and versions verified successfully!')
print(f'torch:           {torch.__version__} (CUDA: {torch.cuda.is_available()})')
print(f'torch_geometric: {torch_geometric.__version__}')
print(f'pyg_lib:         {pyg_lib.__version__}')
print(f'torch_scatter:   {torch_scatter.__version__}')
print(f'torch_sparse:    {torch_sparse.__version__}')
print(f'rdkit:           {rdkit.__version__}')
"

echo ""
echo "Done! Activate with:"
echo "  conda activate ${ENV_NAME}"

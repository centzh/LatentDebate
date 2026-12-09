#!/bin/bash
# Source on the HPC:  source setup.sh
# Home is over quota. uv, Python, and model caches all write under the group volume.

ROOT=/vol/gpudata/vz626-latentdebate

export UV_INSTALL_DIR="$ROOT"
export UV_CACHE_DIR="$ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$ROOT/.local/share/uv/python"
export UV_TOOL_DIR="$ROOT/.local/share/uv/tools"
export UV_TOOL_BIN_DIR="$ROOT/.local/bin"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"
# Cache and the checkout may be on different filesystems.
export UV_LINK_MODE=copy

# uv sizes its rayon pool to every visible core (4MB stack each). On this
# node pthread_create then fails with EAGAIN. These caps are the pool size.
export UV_CONCURRENT_INSTALLS=4
export UV_CONCURRENT_DOWNLOADS=4
export UV_CONCURRENT_BUILDS=1
export UV_CONCURRENT_CACHE_READS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
# hf_xet and hf_transfer are Rust downloaders. Each starts a thread pool
# sized to the whole machine, which hits the same EAGAIN failure.
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export TOKENIZERS_PARALLELISM=false

export XDG_CACHE_HOME="$ROOT/.cache"
export XDG_DATA_HOME="$ROOT/.local/share"
export XDG_CONFIG_HOME="$ROOT/.config"

export HF_HOME="$ROOT/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$ROOT/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$TORCH_HOME/inductor"
export TRITON_CACHE_DIR="$ROOT/.cache/triton"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export TMPDIR="$ROOT/tmp"

export PATH="$UV_INSTALL_DIR:$UV_TOOL_BIN_DIR:$PATH"

mkdir -p \
  "$UV_CACHE_DIR" \
  "$UV_PYTHON_INSTALL_DIR" \
  "$UV_TOOL_DIR" \
  "$UV_TOOL_BIN_DIR" \
  "$XDG_CONFIG_HOME" \
  "$HF_DATASETS_CACHE" \
  "$HUGGINGFACE_HUB_CACHE" \
  "$TORCH_HOME" \
  "$TORCHINDUCTOR_CACHE_DIR" \
  "$TRITON_CACHE_DIR" \
  "$MPLCONFIGDIR" \
  "$PIP_CACHE_DIR" \
  "$TMPDIR"

# Binaries from the first install are already in $ROOT. Do not re-run the
# installer without UV_NO_MODIFY_PATH: it tries to edit ~/.profile and ~/.zshrc.
if [ ! -x "$UV_INSTALL_DIR/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$UV_INSTALL_DIR" UV_NO_MODIFY_PATH=1 sh
fi

hash -r 2>/dev/null || true
echo "uv: $(command -v uv)"
uv --version

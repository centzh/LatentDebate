#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=vz626@ic.ac.uk

# Load your project environment
source /vol/gpudata/vz626-latentdebate/setup.sh

# Optional: verify GPU and environment before running
/usr/bin/nvidia-smi
which python

# Every Food101 class pair. One ViT interchange per image pair, then these four strategies.
uv run causal_abstraction.py food101 \
  --strategy cls_only \
  --strategy cls_patch_only \
  --strategy cls_attention \
  --strategy full_attention
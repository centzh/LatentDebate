#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=vz626@ic.ac.uk

# Load your project environment
source /vol/gpudata/vz626-latentdebate/setup.sh

# Optional: verify GPU and environment before running
/usr/bin/nvidia-smi
which python

# Run your actual job below
uv run causal_abstraction.py food101 cheesecake_chocolate_cake --strategy linear
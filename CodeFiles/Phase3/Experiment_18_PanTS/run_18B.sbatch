#!/bin/bash
#SBATCH --job-name=exp18B_pants
#SBATCH --partition=low
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --array=0-10%3
#SBATCH --output=%x_%A_%a.log

# Array task 0 = labels archive (15.6 GB), 1-10 = the image archives (28-37 GB each).
# At most 3 archives stream at once. No GPU: CPU partition "low".
# The login node cannot reach huggingface.co or cs.jhu.edu; compute nodes can.
# Usage (from this folder):  sbatch run_18B.sbatch
#                            sbatch --array=3 run_18B.sbatch     -> one archive again
# Afterwards:                python Task_18B_PanTS_Download.py check

source ~/venvs/thesis/bin/activate

python -u Task_18B_PanTS_Download.py "$SLURM_ARRAY_TASK_ID"

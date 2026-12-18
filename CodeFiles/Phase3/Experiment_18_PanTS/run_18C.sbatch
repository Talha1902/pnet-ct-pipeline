#!/bin/bash
#SBATCH --job-name=exp18C_enhancement
#SBATCH --partition=low
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log

# Lesion vs pancreas HU for every downloaded PanTS candidate. CPU only.
# Usage (from this folder, after all run_18B tasks have finished):  sbatch run_18C.sbatch

source ~/venvs/thesis/bin/activate

python -u Task_18C_PanTS_Enhancement.py

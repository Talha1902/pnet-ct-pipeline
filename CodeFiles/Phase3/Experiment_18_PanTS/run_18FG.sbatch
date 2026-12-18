#!/bin/bash
#SBATCH --job-name=exp18FG_figures
#SBATCH --partition=low
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log

# After 18E, CPU only:
#   18F  pictures of the masks before and after fine-tuning
#   18G  the 18C brightness rule on the 38 CTpred pNETs
# Usage (from this folder):  sbatch run_18FG.sbatch

source ~/venvs/thesis/bin/activate

python -u Task_18F_Figures.py
python -u Task_18G_CTpred_Enhancement.py

#!/bin/bash
#SBATCH --job-name=exp18E_compare
#SBATCH --partition=gpuq
#SBATCH --nodelist=gpunode002
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.log

# Fine-tuned nnU-Net (18D) vs the original Task007 nnU-Net.
#   1. original fold 0 on the 62 held-out PanTS cases (the fine-tuned model's are in its validation_raw)
#   2. original fold 0 and the fine-tuned model on the 38 CTpred patients
#      (the original 5-fold ensemble predictions come from Exp 16)
#   3. comparison                                    (Task_18E_Compare_Models.py)
# nnUNet_predict skips cases already predicted, so after an interruption just submit again.
# The radiologist package is not touched.
# Usage (from this folder):  sbatch run_18E.sbatch
THESIS=~/Thesis_Folder
OUT=$THESIS/Results/_Phase3_Experiment18E_Compare
FT=$THESIS/Results/_Phase3_Experiment18D_FineTune
FOLD=$THESIS/Models/nnUNet_v1_finetune/nnUNet/3d_fullres/Task600_PanTS/nnUNetTrainerV2_FineTune__nnUNetPlans_pretrained_Task007/fold_0

export nnUNet_raw_data_base=$FT/nnunet_raw
export nnUNet_preprocessed=$FT/nnunet_preprocessed
# torch 2.6 defaults to weights_only loading, which the v1 checkpoints do not support
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# inputs = one symlink per CT, named <case>_0000.nii.gz as nnU-Net expects
mkdir -p $OUT/input_ctpred $OUT/input_pants
for P in $(seq -f "PAN_%02g" 1 38); do
    ln -sfn $THESIS/Results/_Phase2_Experiment10D_Baseline_NIfTI/$P/baseline_ct.nii.gz $OUT/input_ctpred/${P}_0000.nii.gz
done
for F in $FOLD/validation_raw/*.nii.gz; do
    C=$(basename $F .nii.gz)
    ln -sfn $FT/nnunet_raw/nnUNet_raw_data/Task600_PanTS/imagesTr/${C}_0000.nii.gz $OUT/input_pants/${C}_0000.nii.gz
done
echo "PanTS held-out cases: $(ls $OUT/input_pants | wc -l)"

source ~/venvs/nnunetv1/bin/activate
NNUNET=$(python -c "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec('nnunet').origin))")
cp nnUNetTrainerV2_FineTune.py $NNUNET/training/network_training/nnUNet_variants/
nvidia-smi --query-gpu=name,memory.total --format=csv

date
RESULTS_FOLDER=$THESIS/Models/nnUNet_v1_results nnUNet_predict -i $OUT/input_pants -o $OUT/pred_pants_original_f0 \
    -t Task007_Pancreas -m 3d_fullres -f 0 --num_threads_preprocessing 4 --num_threads_nifti_save 2 || exit 1
date
RESULTS_FOLDER=$THESIS/Models/nnUNet_v1_results nnUNet_predict -i $OUT/input_ctpred -o $OUT/pred_ctpred_original_f0 \
    -t Task007_Pancreas -m 3d_fullres -f 0 --num_threads_preprocessing 4 --num_threads_nifti_save 2 || exit 1
date
RESULTS_FOLDER=$THESIS/Models/nnUNet_v1_finetune nnUNet_predict -i $OUT/input_ctpred -o $OUT/pred_ctpred_finetuned \
    -t 600 -m 3d_fullres -tr nnUNetTrainerV2_FineTune -p nnUNetPlans_pretrained_Task007 -f 0 \
    --num_threads_preprocessing 4 --num_threads_nifti_save 2 || exit 1
date
deactivate

source ~/venvs/thesis/bin/activate
python -u Task_18E_Compare_Models.py
date

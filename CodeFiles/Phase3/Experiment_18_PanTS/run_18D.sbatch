#!/bin/bash
#SBATCH --job-name=exp18D_finetune
#SBATCH --partition=gpuq
#SBATCH --nodelist=gpunode002
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00
#SBATCH --output=%x_%j.log

# Fine-tune the pretrained nnU-Net v1 Task007 (3d_fullres, fold 0) on the 307 PanTS cases.
#   1. Task600_PanTS in nnU-Net raw format          (Task_18D_Prepare_nnUNet.py)
#   2. preprocessing with the Task007 plans, so spacing, patch size and CT normalisation
#      are exactly those of the pretrained model
#   3. training, fold 0 (80% train / 20% PanTS validation), fp32 because the P40 is very
#      slow in fp16
# Every step is skipped when already done, so after an interruption just submit again.
# Usage (from this folder):  sbatch run_18D.sbatch
THESIS=~/Thesis_Folder
OUT=$THESIS/Results/_Phase3_Experiment18D_FineTune
PRETRAINED=$THESIS/Models/nnUNet_v1_Task007/3d_fullres/Task007_Pancreas/nnUNetTrainerV2__nnUNetPlansv2.1

export nnUNet_raw_data_base=$OUT/nnunet_raw
export nnUNet_preprocessed=$OUT/nnunet_preprocessed
# separate results folder: the Task007 models stay untouched
export RESULTS_FOLDER=$THESIS/Models/nnUNet_v1_finetune
export FINETUNE_WEIGHTS=$PRETRAINED/fold_0/model_final_checkpoint.model
export FINETUNE_EPOCHS=150
# torch 2.6 defaults to weights_only loading, which the v1 checkpoints do not support
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
mkdir -p $OUT $RESULTS_FOLDER

source ~/venvs/thesis/bin/activate
python -u Task_18D_Prepare_nnUNet.py || exit 1
deactivate

source ~/venvs/nnunetv1/bin/activate
NNUNET=$(python -c "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec('nnunet').origin))")
cp nnUNetTrainerV2_FineTune.py $NNUNET/training/network_training/nnUNet_variants/

date
if [ ! -f $OUT/.preprocessed ]; then
    # the 2020 Task007 plans predate the 'preprocessor_name' key the pretrained planner reads;
    # GenericPreprocessor is what nnU-Net v1 uses for 3D. The original plans file is not changed.
    python -c "
import pickle, sys
plans = pickle.load(open('$PRETRAINED/plans.pkl', 'rb'))
plans.setdefault('preprocessor_name', 'GenericPreprocessor')
pickle.dump(plans, open('$OUT/Task007_plans_for_finetune.pkl', 'wb'))
" || exit 1
    nnUNet_plan_and_preprocess -t 600 -pl2d None -pl3d ExperimentPlanner3D_v21_Pretrained \
        -overwrite_plans $OUT/Task007_plans_for_finetune.pkl \
        -overwrite_plans_identifier Task007 -tl 2 -tf 6 || exit 1
    touch $OUT/.preprocessed
fi
date

nvidia-smi --query-gpu=name,memory.total --format=csv
FOLD=$RESULTS_FOLDER/nnUNet/3d_fullres/Task600_PanTS/nnUNetTrainerV2_FineTune__nnUNetPlans_pretrained_Task007/fold_0
CONTINUE=""
[ -f $FOLD/model_latest.model ] && CONTINUE="-c"
nnUNet_train 3d_fullres nnUNetTrainerV2_FineTune 600 0 -p nnUNetPlans_pretrained_Task007 --fp32 $CONTINUE
date

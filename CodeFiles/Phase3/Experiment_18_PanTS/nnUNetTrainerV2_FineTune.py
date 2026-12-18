"""nnU-Net v1 trainer for fine-tuning the pretrained Task007 model on PanTS (Exp 18D).

nnU-Net's own -pretrained_weights skips the segmentation heads. Our task has the same
labels as Task007 (background, pancreas, tumor), so every layer is loaded here, from the
checkpoint in FINETUNE_WEIGHTS. Fine-tuning changes three defaults:

    epochs        FINETUNE_EPOCHS (default 150) instead of 1000
    learning rate 1e-3 instead of 1e-2, so the pretrained weights are adjusted, not overwritten
    checkpoint    every 10 epochs, so an interrupted job continues with -c

run_18D.sbatch copies this file into nnunet/training/network_training/nnUNet_variants/,
where nnUNet_train looks for trainer classes.
"""
import os

import torch

from nnunet.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2


class nnUNetTrainerV2_FineTune(nnUNetTrainerV2):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.max_num_epochs = int(os.environ.get("FINETUNE_EPOCHS", 150))

        self.initial_lr = 1e-3

        self.save_every = 10

    def initialize_network(self):

        super().initialize_network()

        weights = os.environ.get("FINETUNE_WEIGHTS")

        if not weights:

            return

        state = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"]

        state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}

        # strict: the architecture must be exactly the pretrained one
        self.network.load_state_dict(state)

        self.print_to_log_file(f"Loaded all pretrained weights (including segmentation heads) from {weights}")

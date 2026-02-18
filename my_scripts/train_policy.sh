#!/bin/bash

# Local dataset directory (inside your project)
DATASET_DIR="./datasets/pick_cube"

# Suppress ALL UserWarnings (including torchvision deprecation warnings in worker processes)
export PYTHONWARNINGS="ignore::UserWarning"

# python -W ignore -m lerobot.scripts.lerobot_train \
#     --dataset.repo_id=benedictquartey/pick_cube \
#     --dataset.root=${DATASET_DIR} \
#     --dataset.video_backend=pyav \
#     --policy.type=diffusion \
#     --output_dir=outputs/train/diffusion_pick_cube \
#     --job_name=diffusion_pick_cube \
#     --policy.device=mps \
#     --steps=10000 \
#     --save_freq=10000 \
#     --wandb.enable=true \
#     --policy.push_to_hub=false \
#     --policy.private=true

python -W ignore -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=benedictquartey/pack_cubes_align_red \
    --dataset.root=${DATASET_DIR} \
    --dataset.video_backend=pyav \
    --policy.type=diffusion \
    --output_dir=outputs/train/diffusion_pack_cubes_align_red \
    --job_name=diffusion_pack_cubes_align_red \
    --policy.device=mps \
    --steps=100 \
    --save_freq=100 \
    --wandb.enable=true \
    --policy.repo_id=benedictquartey/pack_cube_align_red_policy \
    --policy.push_to_hub=true \
    --policy.private=true
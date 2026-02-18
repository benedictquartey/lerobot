#!/bin/bash

# For local datasets, you need both:
#   --dataset.repo_id = the dataset folder name
#   --dataset.root = the parent directory containing the dataset

# Full path to the dataset (the folder containing meta/info.json)
# ROOT_DIR="./datasets/pick_cube"

ROOT_DIR="./datasets/pack_cubes_fixed_order"
# Dataset name (used as identifier)
# DATASET_NAME="pick_cube"
DATASET_NAME="pack_cubes_fixed_order"

# Episode to replay (0, 1, 2, etc.)
EPISODE=19

# For LOCAL datasets: use just the folder name as repo_id (not user/repo format)
# For HuggingFace datasets: use user/repo format and omit --dataset.root
lerobot-replay \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem5AB01807441 \
    --robot.id=benbot_follower_arm \
    --dataset.repo_id=${DATASET_NAME} \
    --dataset.root=${ROOT_DIR} \
    --dataset.episode=${EPISODE}

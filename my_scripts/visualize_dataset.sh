#!/bin/bash

# Local dataset directory (inside your project)
# DATASET_DIR="./datasets/pack_cubes"
# HF_USER="benedictquartey"
# TASK="pack_cubes"

DATASET_DIR="./pact_toolkit/segmented_data/align_red"
HF_USER="benedictquartey"
TASK="align_red"

# Episode to visualize (0-indexed)
EPISODE=0

# Use pyav backend (avoids torchcodec FFmpeg version issues)
export VIDEO_BACKEND=pyav

python -c "
import sys, logging, rerun as rr
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.lerobot_dataset_viz import visualize_dataset

repo_id = '${HF_USER}/${TASK}'
root = '${DATASET_DIR}'
episode = ${EPISODE}

logging.basicConfig(level=logging.INFO)
dataset = LeRobotDataset(repo_id, episodes=[episode], root=root, video_backend='pyav')
visualize_dataset(dataset, episode_index=episode)
"

#!/bin/bash

# Local evaluation dataset directory (inside your project)
EVAL_DATASET_DIR="./datasets/eval_pick_cube"
policy_path="outputs/train/diffusion_pick_cube/checkpoints/last/pretrained_model"

lerobot-record \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem5AB01807441 \
    --robot.id=benbot_follower_arm \
    --robot.cameras='{ hand_eye: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}' \
    --display_data=true \
    --dataset.repo_id=benedictquartey/eval_pick_cube \
    --dataset.root=${EVAL_DATASET_DIR} \
    --dataset.single_task="Pick up the cube" \
    --dataset.num_episodes=10 \
    --dataset.push_to_hub=False \
    --dataset.private=true \
    --policy.path=${policy_path}

#!/bin/bash

# Local dataset directory (inside your project)
TASK="pack_cubes_fixed_order"
DATASET_DIR="./datasets/${TASK}"
HF_USER="benedictquartey"

#RED #Yellow #Green #Blue

lerobot-record \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem5AB01807441 \
    --robot.id=benbot_follower_arm \
    --teleop.type=so101_leader \
    --teleop.port=/dev/tty.usbmodem5AB01801561 \
    --teleop.id=benbot_leader_arm \
    --robot.cameras='{ hand_eye: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: 1, width: 1280, height: 720, fps: 30}}' \
    --display_data=true \
    --dataset.repo_id=${HF_USER}/${TASK} \
    --dataset.root=${DATASET_DIR} \
    --dataset.single_task="${TASK}" \
    --dataset.episode_time_s=200 \
    --dataset.reset_time_s=200 \
    --dataset.push_to_hub=False \
    --dataset.private=true \
    --dataset.num_episodes=10 \
    --dataset.video_encoding_batch_size=1 \
    --dataset.vcodec=h264 \
    --resume=true 
    


#upload dataset to hugging face
    # huggingface-cli upload benedictquartey/pick_cube ./datasets/pick_cube --repo-type dataset

#to resume recording, add"
    # --resume=true to the command 
    # --dataset.num_episodes=10  
#if you want to record 10 more episodes.

#   huggingface-cli upload benedictquartey/pack_cubes_fixed_order ./datasets/pack_cubes_fixed_order --repo-type dataset
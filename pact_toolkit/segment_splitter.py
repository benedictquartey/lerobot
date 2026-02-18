# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.
"""
High-Level Description:
Script for extracting and composing data segments from demonstrations based on a skill config file.
Outputs segments in LeRobot dataset format.
"""

import argparse
import json
from os import makedirs
from os.path import exists, join
from pathlib import Path

import numpy as np
import yaml
from utils.demodata_classes import DemoData, load_config
from utils.segment_utils import (
    chunks,
    complex_compose,
    generate_mp4,
    load_annotated_data,
    one_hot_to_predicate_list,
    one_hot_to_skill,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="segment_extractor", description="Extract segments and compositions from demonstration data"
    )
    parser.add_argument(
        "--main_config", default="", type=str, help="Path to the main config file"
    )
    parser.add_argument(
        "--skill_config", default="", type=str, help="Path to the skill config file"
    )
    parser.add_argument(
        "--output_path", default=".", type=str, help="Path to store results"
    )
    parser.add_argument(
        "--save_preview",
        action="store_true",
        default=False,
        help="Save MP4 video preview of each segment",
    )
    parser.add_argument(
        "--subskills",
        action="store_true",
        default=False,
        help="Extract subskills based on the config file",
    )
    parser.add_argument(
        "--compositions",
        action="store_true",
        default=False,
        help="Extract compositions based on the config file",
    )
    parser.add_argument(
        "--goal_buffer", default=0, type=int, help="Buffer timesteps to add to goal labels"
    )
    parser.add_argument(
        "--batch_size", default=10, type=int, help="Batch size for incremental processing"
    )
    parser.add_argument(
        "--label_type",
        default="skills",
        type=str,
        choices=["skills", "predicates"],
        help="Type of label to use for segmentation",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.main_config)
    print(f"Dataset: {config.dataset_path}")
    print(f"Episodes: {len(config.episodes)}")
    
    # Load motor names from source dataset
    from utils.lerobot_adapter import load_lerobot_info
    source_info = load_lerobot_info(Path(config.dataset_path))
    state_names = source_info.get("features", {}).get("observation.state", {}).get("names")
    action_names = source_info.get("features", {}).get("action", {}).get("names")

    # Load skill information
    with open(args.skill_config) as f:
        skill_config = yaml.safe_load(f)
    
    compositions = skill_config.get("compositions", {})
    skill_set = {}
    for skill_name in skill_config["demo_subskills"]:
        skill_set[skill_name] = skill_config["demo_subskills"][skill_name]["goal_state_in_demo"]

    outfolder = args.output_path + "/"
    if not exists(outfolder):
        makedirs(outfolder)

    # Determine jobs based on mode
    jobs: dict = {}
    label_type = args.label_type

    if args.compositions:
        print("**************************\nExtracting Compositions\n**************************")
        for comp in compositions:
            jobs[comp] = {
                "segment_sequence": compositions[comp].get("segment_sequence", []),
                "reversed_segments": compositions[comp].get("reversed_segments", []),
            }
    elif args.subskills:
        print("**************************\nExtracting Subskills\n**************************")
        for subskill in skill_set.keys():
            jobs[subskill] = {
                "segment_sequence": [subskill],
                "reversed_segments": [],
            }
    else:
        print("Pass either --compositions or --subskills when running segment_splitter")
        exit()

    print(f"Jobs: {jobs}\n")
    
    # Get episode indices
    episode_indices = config.episodes
    print(f"Total Episodes: {len(episode_indices)}")

    start_distribution: dict = {"observation_state": {}, "action": {}}

    # Build canonical augmented skill set (same logic as in create_skill_timestep_labels)
    # This ensures consistent skill indexing across all episodes
    augmented_skill_set = {}
    for skill in skill_set:
        augmented_skill_set["executing_" + skill] = skill_set[skill]
        augmented_skill_set[skill + "_goalstep"] = skill_set[skill]
    
    # Create canonical skill index map (sorted alphabetically for consistency)
    canonical_skill_list = sorted(augmented_skill_set.keys())
    canonical_skill_symbol_map = {skill: idx for idx, skill in enumerate(canonical_skill_list)}
    
    print(f"Canonical skill set ({len(canonical_skill_list)} skills): {canonical_skill_list}")
    
    # Accumulate predicate combinations across all batches
    accumulated_predicate_combinations = set()

    for segment_name in jobs:
        batch_size = min(len(episode_indices), args.batch_size)
        chunk_size = max(1, len(episode_indices) // batch_size)
        print(f"Batch size: {batch_size} || Chunk size: {chunk_size}")
        episode_slices = chunks(episode_indices, chunk_size)

        print(f"----------------\nComposing '{segment_name}' || Batches: {len(episode_slices)}\n----------------")
        segment_sequence = jobs[segment_name]["segment_sequence"]
        reversed_segments = jobs[segment_name]["reversed_segments"]

        start_distribution["observation_state"][segment_name] = {}
        start_distribution["action"][segment_name] = {}

        # Initialize LeRobot writer for this segment
        from utils.lerobot_adapter import LeRobotDatasetWriter
        
        segment_dataset_path = Path(outfolder) / segment_name
        writer = LeRobotDatasetWriter(
            output_path=segment_dataset_path,
            fps=config.fps,
            robot_type=config.robot_type,
            task_description=f"Skill: {segment_name}",
            state_names=state_names,
            action_names=action_names,
        )

        for slice_idx, episode_slice in enumerate(episode_slices):
            print(f"\nProcessing batch {slice_idx + 1}/{len(episode_slices)}: episodes {episode_slice}")

            # Load annotated data for this batch
            demo_data_list, predicate_symbol_maps, skill_symbol_maps = load_annotated_data(
                dataset_path=config.dataset_path,
                episode_indices=episode_slice,
                predicate_map=config.predicate_index_map,
                skill_set=skill_set,
                goal_label_buffer=args.goal_buffer,
                label_type=label_type,
            )

            print(f"Loaded {len(demo_data_list)} episodes")
            
            # Accumulate predicate combinations
            for sym_map in predicate_symbol_maps:
                for symbol, predicates in sym_map.items():
                    if predicates:
                        accumulated_predicate_combinations.add(predicates)

            for demo_data in demo_data_list:
                print(f"\nExtracting '{segment_name}' from {demo_data.demo_name}")
                print(f"Segment sequence: {segment_sequence} || Reversed: {reversed_segments}")

                # Compose segments
                composed_demo_data = complex_compose(
                    segment_sequence,
                    reversed_segments,
                    demo_data,
                    config.predicate_index_map,
                    skill_set,
                    exact_match=False,
                    label_type=label_type,
                )

                print("Segment shapes:")
                print(f"  observation_state: {composed_demo_data.robot_state.observation_state.shape}")
                print(f"  action:            {composed_demo_data.robot_state.action.shape}")
                for camera in config.workspace_cameras:
                    print(f"  {camera}_rgb: {composed_demo_data.world_state.rgb_data[camera].shape}")

                # Skip empty segments
                if composed_demo_data.robot_state.observation_state.shape[0] == 0:
                    print(f"Skipping empty segment {segment_name} from {demo_data.demo_name}")
                    continue

                # Record start distributions
                start_distribution["observation_state"][segment_name][demo_data.demo_name] = (
                    composed_demo_data.robot_state.observation_state[0].tolist()
                )
                start_distribution["action"][segment_name][demo_data.demo_name] = (
                    composed_demo_data.robot_state.action[0].tolist()
                )

                # Prepare labels as dicts (human-readable)
                predicate_labels_dict = {
                    str(idx): one_hot_to_predicate_list(label, config.predicate_index_map)
                    for idx, label in enumerate(composed_demo_data.labels.predicate_labels)
                }
                # Use canonical skill set for consistent decoding
                skill_labels_dict = {
                    str(idx): one_hot_to_skill(label, augmented_skill_set)
                    for idx, label in enumerate(composed_demo_data.labels.skill_labels)
                }
                
                # Prepare predicate labels as vectors (multi-hot - useful since multiple predicates can be true)
                # Skill labels vector is NOT needed - skill is one-hot, reconstruct from name + label_config.json
                predicate_labels_vector_dict = {
                    str(idx): label.tolist()
                    for idx, label in enumerate(composed_demo_data.labels.predicate_labels)
                }
                
                # Compute task progress (linear 0.0 to 1.0 based on position in episode)
                num_frames = len(composed_demo_data.labels.predicate_labels)
                task_progress = np.linspace(0, 1, num_frames)
                task_progress_dict = {
                    str(idx): float(progress)
                    for idx, progress in enumerate(task_progress)
                }

                # Get episode index before adding
                episode_idx = writer.episode_count

                # Add episode with annotations
                writer.add_episode(
                    composed_demo_data,
                    sparse_annotations=composed_demo_data.annotation_groundtruth,
                    dense_annotations={
                        "predicate_labels": predicate_labels_dict,
                        "skill_labels": skill_labels_dict,
                        "predicate_labels_vector": predicate_labels_vector_dict,
                        "task_progress": task_progress_dict,
                    },
                )
                print(f"Added episode {episode_idx} to dataset")

                # Save MP4 preview
                if args.save_preview:
                    print(f"Generating preview for {demo_data.demo_name}")
                    sample_camera = config.workspace_cameras[0]
                    frames = composed_demo_data.world_state.rgb_data[sample_camera]
                    
                    preview_dir = join(outfolder, segment_name, "previews")
                    if not exists(preview_dir):
                        makedirs(preview_dir)
                    mp4_path = join(preview_dir, f"{demo_data.demo_name}_view.mp4")
                    generate_mp4(frames, fps=config.fps, output_path=mp4_path)

        # Finalize dataset for this segment
        print(f"\nFinalizing dataset for '{segment_name}'...")
        writer.finalize()
        print(f"✅ Dataset saved at {segment_dataset_path}")

    print("\n**************************\nSegment Extraction Complete!\n**************************")
    
    # Save start distributions
    print("Saving segment start distributions...")
    with open(join(outfolder, "segment_start_distribution.json"), "w") as f:
        json.dump(start_distribution, f, indent=2)

    # Build predicate combinations map (for debugging/visualization only)
    # Shows unique predicate combinations observed in the data
    final_predicate_combinations = {}
    for i, combination in enumerate(sorted(accumulated_predicate_combinations, key=lambda x: str(x))):
        final_predicate_combinations[f"P{i+1}"] = list(combination)
    
    # Note: skill_symbol_map is NOT needed - use label_config.json with skill_index_map instead
    # The skill is one-hot, so skill_name + index map is sufficient to reconstruct vectors

    predicate_combinations_path = join(outfolder, "predicate_combinations.json")
    with open(predicate_combinations_path, "w") as f:
        json.dump(final_predicate_combinations, f, indent=2)

    print(f"Predicate combinations saved at {predicate_combinations_path}")
    
    # Save canonical label config (source of truth for index mappings)
    label_config = {
        "predicate_index_map": config.predicate_index_map,
        "skill_index_map": canonical_skill_symbol_map,
        "base_skills": list(skill_set.keys()),
        "augmented_skills": canonical_skill_list,
        "predicate_list": config.predicate_list,
    }
    label_config_path = join(outfolder, "label_config.json")
    with open(label_config_path, "w") as f:
        json.dump(label_config, f, indent=2)
    
    print(f"Label config (canonical index maps) saved at {label_config_path}")

# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

"""
High-Level Description:
Provides utility functions for segmenting and processing demonstration data.
Works with LeRobot dataset format.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Union

import imageio
import numpy as np
from utils.demodata_classes import DemoData, LabelData, RobotStateData, WorldStateData


def find_matching_indices_skills(array: np.ndarray, one_hot_vector: np.ndarray) -> np.ndarray:
    """
    Finds indices where the one-hot encoded skills match across all columns.

    Args:
        array: The array of one-hot encoded skills.
        one_hot_vector: The one-hot encoded skill to match.

    Returns:
        The indices where the skills match.
    """
    matches = np.all(array == one_hot_vector, axis=1)
    indices = np.where(matches)[0]
    return indices


def one_hot_to_skill(one_hot_vector: np.ndarray, skill_set: Dict[str, list[str]]) -> Union[str, None]:
    """
    Converts a one-hot encoded vector back to a skill name.

    Args:
        one_hot_vector: The one-hot encoded skill vector.
        skill_set: The mapping of skill names to list of goal predicates.

    Returns:
        The skill name or None if no skill is active.
    """
    skill_list = sorted(list(skill_set.keys()))
    if np.sum(one_hot_vector) == 0:
        return None
    skill_index = np.argmax(one_hot_vector)
    return skill_list[skill_index]


def skill_to_one_hot(skill: str, skill_set: Dict[str, list[str]]) -> np.ndarray:
    """
    Converts a skill name to a one-hot encoded vector.

    Args:
        skill: The skill name.
        skill_set: The mapping of skill names to list of goal predicates.

    Returns:
        The one-hot encoded skill vector.
    """
    skill_list = sorted(list(skill_set.keys()))
    num_classes = len(skill_list)
    onehot = np.zeros(num_classes)
    onehot[skill_list.index(skill)] = 1
    return onehot


def multi_predicate_one_hot(true_predicates: List[str], predicate_map: Dict[str, int]) -> np.ndarray:
    """
    Converts a list of predicates to a one-hot encoded vector.

    Args:
        true_predicates: The list of active predicates.
        predicate_map: The mapping of predicate names to indices.

    Returns:
        The one-hot encoded predicate vector.
    """
    true_predicates = sorted(true_predicates)
    num_classes = len(predicate_map)
    one_hot_label = np.zeros(num_classes)
    for state in true_predicates:
        if state in predicate_map:
            state_index = predicate_map[state]
            one_hot_label[state_index] = 1
    return one_hot_label


def one_hot_to_predicate_list(one_hot: np.ndarray, predicate_map: Dict[str, int]) -> List[str]:
    """
    Converts a one-hot encoded vector back to a list of predicates.

    Args:
        one_hot: The one-hot encoded predicate vector.
        predicate_map: The mapping of predicate names to indices.

    Returns:
        The list of active predicates.
    """
    predicate_list = []
    for predicate, idx in predicate_map.items():
        if one_hot[idx] == 1:
            predicate_list.append(predicate)
    return predicate_list


def chunks(to_split: List, n: int) -> List[List]:
    """
    Splits a list into evenly sized chunks.

    Args:
        to_split: The list to be split.
        n: The size of each chunk.

    Returns:
        A list of chunks.
    """
    return [to_split[i : i + n] for i in range(0, len(to_split), n)]


def generate_mp4(frames: List[np.ndarray], output_path: str = "output.mp4", fps: int = 30) -> None:
    """
    Generates an MP4 video from a sequence of frames using ffmpeg.

    Args:
        frames: List of frames (H, W, 3) uint8 arrays.
        output_path: Path where the MP4 will be saved.
        fps: Frames per second for the output video.
    """
    if len(frames[0].shape) == 2:
        frames = [np.stack((frame,) * 3, axis=-1) for frame in frames]

    writer = imageio.get_writer(output_path, fps=fps, codec="libx264", pixelformat="yuv420p")
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f"MP4 saved at {output_path}")


def complex_compose(
    sequence: List[Union[List[str], str]],
    sequence_to_reverse: List[Union[List[str], str]],
    demo_data: DemoData,
    predicate_map: Dict[str, int],
    skill_set: Dict[str, List[str]],
    exact_match: bool = False,
    label_type: str = "skills",
) -> DemoData:
    """
    Composes and optionally reverses segments of data based on provided predicate/skill sequence.

    Args:
        sequence: List of label sequences to compose.
        sequence_to_reverse: Sequences to reverse.
        demo_data: The demo data to process.
        predicate_map: Predicate name to indices dictionary.
        skill_set: Skill set dictionary.
        exact_match: If True, only retrieves segments where all specified predicates are active.
        label_type: Type of label to use ('skills' or 'predicates').

    Returns:
        A new DemoData instance with the composed data.
    """
    world_cameras = demo_data.camera_choices
    composed_robot_state = RobotStateData(
        observation_state=[],
        action=[],
        timestamps=[],
    )
    
    # Check if depth data is available (not for LeRobot datasets typically)
    has_depth = any(
        demo_data.world_state.depth_data.get(cam) is not None 
        for cam in world_cameras
    ) if isinstance(demo_data.world_state.depth_data, dict) else False
    
    composed_world_state = WorldStateData(
        keypoint_idxs=demo_data.world_state.keypoint_idxs,
        workspace_args=demo_data.world_state.workspace_args,
        world_state_timestamps=[],
        extrinsics_data={camera: [] for camera in world_cameras},
        intrinsics_data={camera: [] for camera in world_cameras},
        rgb_data={camera: [] for camera in world_cameras},
        depth_data={camera: [] for camera in world_cameras} if has_depth else {camera: None for camera in world_cameras},
    )
    composed_labels = LabelData(predicate_labels=[], skill_labels=[])

    for segment_labels in sequence:
        reverse = segment_labels in sequence_to_reverse

        if reverse:
            print(f"Extracting reversed segment    || '{segment_labels}'")
            segment_data = reverse_segment(
                segment_labels, demo_data, predicate_map, skill_set, exact_match, label_type=label_type,
            )
        else:
            print(f"Extracting segment             || '{segment_labels}'")
            segment_data = get_data_segment(
                segment_labels, demo_data, predicate_map, skill_set, exact_match, label_type=label_type,
            )

        if segment_data.robot_state.observation_state.size > 0:
            # Append robot state data
            composed_robot_state.observation_state.extend(segment_data.robot_state.observation_state)
            composed_robot_state.action.extend(segment_data.robot_state.action)
            composed_robot_state.timestamps.extend(segment_data.robot_state.timestamps)

            # Append world state data
            composed_world_state.world_state_timestamps.extend(segment_data.world_state.world_state_timestamps)
            for cam in world_cameras:
                composed_world_state.extrinsics_data[cam].extend(segment_data.world_state.extrinsics_data[cam])
                composed_world_state.intrinsics_data[cam].extend(segment_data.world_state.intrinsics_data[cam])
                composed_world_state.rgb_data[cam].extend(segment_data.world_state.rgb_data[cam])
                # Handle depth data (may be None)
                if composed_world_state.depth_data[cam] is not None:
                    seg_depth = segment_data.world_state.depth_data.get(cam) if isinstance(segment_data.world_state.depth_data, dict) else None
                    if seg_depth is not None:
                        composed_world_state.depth_data[cam].extend(seg_depth)

            # Append labels
            composed_labels.predicate_labels.extend(segment_data.labels.predicate_labels)
            composed_labels.skill_labels.extend(segment_data.labels.skill_labels)

    # Convert lists to numpy arrays
    composed_robot_state.observation_state = np.array(composed_robot_state.observation_state)
    composed_robot_state.action = np.array(composed_robot_state.action)
    composed_robot_state.timestamps = np.array(composed_robot_state.timestamps)

    composed_world_state.world_state_timestamps = np.array(composed_world_state.world_state_timestamps)
    for cam in world_cameras:
        composed_world_state.extrinsics_data[cam] = np.array(composed_world_state.extrinsics_data[cam])
        composed_world_state.intrinsics_data[cam] = np.array(composed_world_state.intrinsics_data[cam])
        composed_world_state.rgb_data[cam] = np.array(composed_world_state.rgb_data[cam])
        if composed_world_state.depth_data[cam] is not None:
            composed_world_state.depth_data[cam] = np.array(composed_world_state.depth_data[cam])

    composed_labels.predicate_labels = np.array(composed_labels.predicate_labels)
    composed_labels.skill_labels = np.array(composed_labels.skill_labels)

    # Create new DemoData instance with composed data
    composed_demo_data = DemoData()
    composed_demo_data.demo_path = demo_data.demo_path
    composed_demo_data.demo_name = demo_data.demo_name
    composed_demo_data.camera_choices = world_cameras
    composed_demo_data.max_timesteps = len(composed_labels.predicate_labels)
    composed_demo_data._is_lerobot = demo_data.is_lerobot()
    composed_demo_data._episode_index = demo_data.get_episode_index()
    composed_demo_data.robot_state = composed_robot_state
    composed_demo_data.world_state = composed_world_state
    composed_demo_data.labels = composed_labels
    composed_demo_data.metadata = demo_data.metadata
    composed_demo_data.annotation_groundtruth = demo_data.annotation_groundtruth

    return composed_demo_data


def load_annotated_data(
    dataset_path: str,
    episode_indices: List[int],
    predicate_map: Dict[str, int],
    skill_set: Dict[str, List[str]],
    goal_label_buffer: int = 0,
    label_type: str = "skills",
) -> Tuple[List[DemoData], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Load annotated data from a LeRobot dataset.
    
    Args:
        dataset_path: Path to LeRobot dataset root
        episode_indices: List of episode indices to load
        predicate_map: Predicate name to index dictionary
        skill_set: Skill set dictionary
        goal_label_buffer: Number of timesteps to buffer the goal labels
        label_type: Type of label to use ('skills' or 'predicates')
        
    Returns:
        Tuple of (demo_data_list, predicate_symbol_maps, skill_symbol_maps)
    """
    demo_data_list = []
    total_predicate_symbol_map = []
    total_skill_symbol_map = []
    
    for episode_index in episode_indices:
        # Load episode using LeRobot adapter
        demo_data = DemoData.from_lerobot(
            dataset_path=dataset_path,
            episode_index=episode_index,
        )
        num_timesteps = demo_data.max_timesteps
        
        # Create predicate labels (skip_video_copy=True to preserve lazy loading)
        predicate_labels, updated_robot_state, updated_world_state = create_predicate_timestep_labels(
            num_timesteps,
            demo_data.annotation_groundtruth,
            predicate_map,
            demo_data.robot_state,
            demo_data.world_state,
            goal_buffer=goal_label_buffer,
            world_cameras=demo_data.camera_choices,
            skip_video_copy=True,  # Keep lazy loader for viewer
        )
        
        # Create skill labels (skip_video_copy=True to preserve lazy loading)
        skill_labels, updated_robot_state, updated_world_state, skill_symbol_map = create_skill_timestep_labels(
            num_timesteps,
            demo_data.annotation_groundtruth,
            predicate_map,
            skill_set,
            demo_data.robot_state,
            demo_data.world_state,
            goal_buffer=goal_label_buffer,
            world_cameras=demo_data.camera_choices,
            skip_video_copy=True,  # Keep lazy loader for viewer
        )
        
        # Update demo_data with labels (keep original world_state with lazy loader)
        demo_data.labels = LabelData(predicate_labels=predicate_labels, skill_labels=skill_labels)
        demo_data.robot_state = updated_robot_state
        # Note: world_state keeps original lazy-loaded rgb_data
        
        demo_data_list.append(demo_data)
        total_skill_symbol_map.append(skill_symbol_map)
        
        # Create predicate symbol map
        unique_combinations = []
        symbol_to_combination_map = {}
        
        for timestep in range(num_timesteps):
            predicates = tuple(one_hot_to_predicate_list(predicate_labels[timestep], predicate_map))
            if predicates not in unique_combinations:
                unique_combinations.append(predicates)
        
        for i, combination in enumerate(unique_combinations):
            short_symbol = f"P{i+1}"
            symbol_to_combination_map[short_symbol] = combination
        
        total_predicate_symbol_map.append(symbol_to_combination_map)
    
    return demo_data_list, total_predicate_symbol_map, total_skill_symbol_map


def create_predicate_timestep_labels(
    num_timesteps: int,
    annotation_groundtruth: Dict[str, List[str]],
    predicate_map: Dict[str, int],
    robot_state: RobotStateData,
    world_state: WorldStateData,
    goal_buffer: int = 0,
    world_cameras: List[str] | None = None,
    skip_video_copy: bool = False,
) -> Tuple[np.ndarray, RobotStateData, WorldStateData]:
    """
    Creates predicate timestep labels and modifies the data accordingly.

    Args:
        num_timesteps: Number of timesteps.
        annotation_groundtruth: Annotation ground truth per timestep.
        predicate_map: Predicate name to index dictionary.
        robot_state: Robot state data.
        world_state: World state data.
        goal_buffer: Number of timesteps to buffer the goal labels.
        world_cameras: List of camera names for workspace.
        
    Returns:
        Tuple of (one-hot encoded predicate labels, updated robot state, updated world state).
    """
    world_cameras = world_cameras if world_cameras is not None else []
    new_robot_state = RobotStateData(
        observation_state=[],
        action=[],
        timestamps=[],
    )
    
    # If skip_video_copy, keep original references (lazy loading preserved)
    if skip_video_copy:
        new_world_state = WorldStateData(
            keypoint_idxs=world_state.keypoint_idxs,
            workspace_args=world_state.workspace_args,
            world_state_timestamps=world_state.world_state_timestamps,
            extrinsics_data=world_state.extrinsics_data,
            intrinsics_data=world_state.intrinsics_data,
            rgb_data=world_state.rgb_data,  # Keep lazy loader
            depth_data=world_state.depth_data,
        )
    else:
        new_world_state = WorldStateData(
            keypoint_idxs=world_state.keypoint_idxs,
            workspace_args=world_state.workspace_args,
            world_state_timestamps=[],
            extrinsics_data={camera: [] for camera in world_cameras},
            intrinsics_data={camera: [] for camera in world_cameras},
            rgb_data={camera: [] for camera in world_cameras},
            depth_data={camera: [] for camera in world_cameras},
        )
    new_timestep_labels = []

    num_classes = len(predicate_map)

    for timestep in range(num_timesteps):
        one_hot_label = np.zeros(num_classes)
        if str(timestep) in annotation_groundtruth:
            state_list = annotation_groundtruth[str(timestep)]
            one_hot_label = multi_predicate_one_hot(state_list, predicate_map)

            # Goal buffering logic
            start = max(0, timestep + 1)
            end = min(num_timesteps, timestep + goal_buffer + 1)

            for _i in range(start, end):
                new_robot_state.observation_state.append(robot_state.observation_state[timestep])
                new_robot_state.action.append(robot_state.action[timestep])
                new_robot_state.timestamps.append(robot_state.timestamps[timestep])

                if not skip_video_copy:
                    new_world_state.world_state_timestamps.append(world_state.world_state_timestamps[timestep])
                    for cam in world_cameras:
                        _safe_append(new_world_state.extrinsics_data[cam], world_state.extrinsics_data[cam], timestep)
                        _safe_append(new_world_state.intrinsics_data[cam], world_state.intrinsics_data[cam], timestep)
                        _safe_append(new_world_state.rgb_data[cam], world_state.rgb_data[cam], timestep)
                        _safe_append(new_world_state.depth_data[cam], world_state.depth_data.get(cam), timestep)

                new_timestep_labels.append(one_hot_label)

        # Append current timestep data
        new_robot_state.observation_state.append(robot_state.observation_state[timestep])
        new_robot_state.action.append(robot_state.action[timestep])
        new_robot_state.timestamps.append(robot_state.timestamps[timestep])

        if not skip_video_copy:
            new_world_state.world_state_timestamps.append(world_state.world_state_timestamps[timestep])
            for cam in world_cameras:
                _safe_append(new_world_state.extrinsics_data[cam], world_state.extrinsics_data[cam], timestep)
                _safe_append(new_world_state.intrinsics_data[cam], world_state.intrinsics_data[cam], timestep)
                _safe_append(new_world_state.rgb_data[cam], world_state.rgb_data[cam], timestep)
                _safe_append(new_world_state.depth_data[cam], world_state.depth_data.get(cam), timestep)
        new_timestep_labels.append(one_hot_label)

    # Forward-fill missing labels
    last_label = np.zeros(num_classes)
    for i in range(len(new_timestep_labels)):
        if np.sum(new_timestep_labels[i]) > 0:
            last_label = new_timestep_labels[i]
        else:
            new_timestep_labels[i] = last_label

    # Convert lists to numpy arrays
    new_robot_state.observation_state = np.array(new_robot_state.observation_state)
    new_robot_state.action = np.array(new_robot_state.action)
    new_robot_state.timestamps = np.array(new_robot_state.timestamps)

    # Only convert world state arrays if we're not using lazy loading
    if not skip_video_copy:
        new_world_state.world_state_timestamps = np.array(new_world_state.world_state_timestamps)
        for cam in world_cameras:
            new_world_state.extrinsics_data[cam] = np.array(new_world_state.extrinsics_data[cam])
            new_world_state.intrinsics_data[cam] = np.array(new_world_state.intrinsics_data[cam])
            new_world_state.rgb_data[cam] = np.array(new_world_state.rgb_data[cam])
            new_world_state.depth_data[cam] = np.array(new_world_state.depth_data[cam])

    return np.array(new_timestep_labels), new_robot_state, new_world_state


def create_skill_timestep_labels(
    num_timesteps: int,
    annotation_groundtruth: Dict[str, List[str]],
    predicate_map: Dict[str, int],
    skill_set: Dict[str, List[str]],
    robot_state: RobotStateData,
    world_state: WorldStateData,
    goal_buffer: int = 0,
    world_cameras: List[str] | None = None,
    skip_video_copy: bool = False,
) -> Tuple[np.ndarray, RobotStateData, WorldStateData, Dict[str, np.ndarray]]:
    """
    Creates skill timestep labels and modifies the data accordingly.

    Args:
        num_timesteps: Number of timesteps.
        annotation_groundtruth: Annotation ground truth per timestep.
        predicate_map: Predicate name to index dictionary.
        skill_set: Skill set dictionary.
        robot_state: Robot state data.
        world_state: World state data.
        goal_buffer: Number of timesteps to buffer the goal labels.
        world_cameras: List of camera names for workspace.
        
    Returns:
        Tuple of (one-hot skill labels, updated robot state, updated world state, skill symbol map).
    """
    world_cameras = world_cameras if world_cameras is not None else []
    new_robot_state = RobotStateData(
        observation_state=[],
        action=[],
        timestamps=[],
    )
    
    # If skip_video_copy, keep original references (lazy loading preserved)
    if skip_video_copy:
        new_world_state = WorldStateData(
            keypoint_idxs=world_state.keypoint_idxs,
            workspace_args=world_state.workspace_args,
            world_state_timestamps=world_state.world_state_timestamps,
            extrinsics_data=world_state.extrinsics_data,
            intrinsics_data=world_state.intrinsics_data,
            rgb_data=world_state.rgb_data,  # Keep lazy loader
            depth_data=world_state.depth_data,
        )
    else:
        new_world_state = WorldStateData(
            keypoint_idxs=world_state.keypoint_idxs,
            workspace_args=world_state.workspace_args,
            world_state_timestamps=[],
            extrinsics_data={camera: [] for camera in world_cameras},
            intrinsics_data={camera: [] for camera in world_cameras},
            rgb_data={camera: [] for camera in world_cameras},
            depth_data={camera: [] for camera in world_cameras},
        )
    new_timestep_labels = []
    labeled_goals = set()

    # Augment skill set (executing comes before goalstep logically)
    augmented_skill_set = {}
    for skill in skill_set:
        augmented_skill_set["executing_" + skill] = skill_set[skill]
        augmented_skill_set[skill + "_goalstep"] = skill_set[skill]

    num_classes = len(augmented_skill_set)
    symbol_to_one_hot = {skill: skill_to_one_hot(skill, augmented_skill_set) for skill in augmented_skill_set}

    for timestep in range(num_timesteps):
        demo_state_list = annotation_groundtruth.get(str(timestep), [])
        demo_pred_one_hot_label = multi_predicate_one_hot(demo_state_list, predicate_map)
        skill_symbol = ""
        is_skill_goal = False

        # Check if current timestep matches a skill goal
        for skill, goal_predicates in skill_set.items():
            skill_goal_one_hot = multi_predicate_one_hot(goal_predicates, predicate_map)
            if np.array_equal(skill_goal_one_hot, demo_pred_one_hot_label):
                if skill not in labeled_goals:
                    labeled_goals.add(skill)
                    is_skill_goal = True
                    skill_symbol = skill + "_goalstep"
                break

        if is_skill_goal:
            skill_one_hot = symbol_to_one_hot[skill_symbol]

            start = max(0, timestep + 1)
            end = min(num_timesteps, timestep + goal_buffer + 1)

            for _ in range(start, end):
                new_robot_state.observation_state.append(robot_state.observation_state[timestep])
                new_robot_state.action.append(robot_state.action[timestep])
                new_robot_state.timestamps.append(robot_state.timestamps[timestep])

                if not skip_video_copy:
                    new_world_state.world_state_timestamps.append(world_state.world_state_timestamps[timestep])
                    for cam in world_cameras:
                        _safe_append(new_world_state.extrinsics_data[cam], world_state.extrinsics_data[cam], timestep)
                        _safe_append(new_world_state.intrinsics_data[cam], world_state.intrinsics_data[cam], timestep)
                        _safe_append(new_world_state.rgb_data[cam], world_state.rgb_data[cam], timestep)
                        _safe_append(new_world_state.depth_data[cam], world_state.depth_data.get(cam), timestep)

                new_timestep_labels.append(skill_one_hot)
        else:
            skill_one_hot = np.zeros(num_classes)

        # Append current timestep data
        new_robot_state.observation_state.append(robot_state.observation_state[timestep])
        new_robot_state.action.append(robot_state.action[timestep])
        new_robot_state.timestamps.append(robot_state.timestamps[timestep])

        if not skip_video_copy:
            new_world_state.world_state_timestamps.append(world_state.world_state_timestamps[timestep])
            for cam in world_cameras:
                _safe_append(new_world_state.extrinsics_data[cam], world_state.extrinsics_data[cam], timestep)
                _safe_append(new_world_state.intrinsics_data[cam], world_state.intrinsics_data[cam], timestep)
                _safe_append(new_world_state.rgb_data[cam], world_state.rgb_data[cam], timestep)
                _safe_append(new_world_state.depth_data[cam], world_state.depth_data.get(cam), timestep)
        new_timestep_labels.append(skill_one_hot)

    # Backtracking: Fill in missing labels with 'executing' versions
    last_label = np.zeros(num_classes)
    for i in range(len(new_timestep_labels) - 1, -1, -1):
        if np.sum(new_timestep_labels[i]) > 0:
            last_label = new_timestep_labels[i]
        else:
            last_label_skill_name = one_hot_to_skill(last_label, augmented_skill_set)
            if last_label_skill_name is not None:
                base_skill_name = last_label_skill_name.replace("_goalstep", "").replace("executing_", "")
                executing_skill_symbol = "executing_" + base_skill_name
                last_label = symbol_to_one_hot[executing_skill_symbol]
                new_timestep_labels[i] = last_label

    # Convert lists to numpy arrays
    new_robot_state.observation_state = np.array(new_robot_state.observation_state)
    new_robot_state.action = np.array(new_robot_state.action)
    new_robot_state.timestamps = np.array(new_robot_state.timestamps)

    # Only convert world state arrays if we're not using lazy loading
    if not skip_video_copy:
        new_world_state.world_state_timestamps = np.array(new_world_state.world_state_timestamps)
        for cam in world_cameras:
            new_world_state.extrinsics_data[cam] = np.array(new_world_state.extrinsics_data[cam])
            new_world_state.intrinsics_data[cam] = np.array(new_world_state.intrinsics_data[cam])
            new_world_state.rgb_data[cam] = np.array(new_world_state.rgb_data[cam])
            new_world_state.depth_data[cam] = np.array(new_world_state.depth_data[cam])

    return np.array(new_timestep_labels), new_robot_state, new_world_state, symbol_to_one_hot


def _safe_append(target_list: List, source_array, timestep: int) -> None:
    """Safely append data from source array to target list, handling None and index errors."""
    if source_array is None:
        return
    try:
        target_list.append(source_array[timestep])
    except (IndexError, TypeError):
        pass


def reverse_segment(
    segment_labels: Union[List[str], str],
    demo_data: DemoData,
    predicate_map: Dict[str, int],
    skill_set: Dict[str, List[str]],
    exact_match: bool = False,
    label_type: str = "skills",
) -> DemoData:
    """
    Reverses a segment of data based on the given skill or predicate labels.

    Args:
        segment_labels: The labels defining the segment to reverse.
        demo_data: The demo data to process.
        predicate_map: Predicate name to indices dictionary.
        skill_set: Skill set dictionary.
        exact_match: If True, requires exact label matching.
        label_type: Type of labels to use ('skills' or 'predicates').

    Returns:
        A new DemoData instance with the reversed segment.
    """
    world_cameras = demo_data.camera_choices
    segment_data = get_data_segment(
        segment_labels, demo_data, predicate_map, skill_set, exact_match, label_type=label_type,
    )

    reversed_demo_data = DemoData()
    if segment_data.robot_state.observation_state.size > 0:
        reversed_demo_data.robot_state = RobotStateData(
            observation_state=segment_data.robot_state.observation_state[::-1],
            action=segment_data.robot_state.action[::-1],
            timestamps=segment_data.robot_state.timestamps[::-1],
        )
        
        # Handle depth data reversal
        depth_data = {}
        for cam in world_cameras:
            d = segment_data.world_state.depth_data.get(cam) if isinstance(segment_data.world_state.depth_data, dict) else None
            depth_data[cam] = d[::-1] if d is not None else None
        
        reversed_demo_data.world_state = WorldStateData(
            keypoint_idxs=segment_data.world_state.keypoint_idxs,
            workspace_args=segment_data.world_state.workspace_args,
            world_state_timestamps=segment_data.world_state.world_state_timestamps[::-1],
            extrinsics_data={cam: segment_data.world_state.extrinsics_data[cam][::-1] for cam in world_cameras},
            intrinsics_data={cam: segment_data.world_state.intrinsics_data[cam][::-1] for cam in world_cameras},
            rgb_data={cam: segment_data.world_state.rgb_data[cam][::-1] for cam in world_cameras},
            depth_data=depth_data,
        )
        reversed_demo_data.labels = LabelData(
            predicate_labels=segment_data.labels.predicate_labels[::-1],
            skill_labels=segment_data.labels.skill_labels[::-1],
        )
        reversed_demo_data.metadata = demo_data.metadata
        reversed_demo_data.annotation_groundtruth = demo_data.annotation_groundtruth

    return reversed_demo_data


def get_data_segment(
    segment_labels: Union[List[str], str],
    demo_data: DemoData,
    predicate_map: Dict[str, int],
    skill_set: Dict[str, List[str]],
    exact_match: bool = False,
    label_type: str = "skills",
) -> DemoData:
    """
    Retrieves data segments based on the given labels.

    Args:
        segment_labels: The labels defining the segment.
        demo_data: The demo data to process.
        predicate_map: Predicate name to indices dictionary.
        skill_set: Skill set dictionary.
        exact_match: If True, requires exact label matching.
        label_type: Type of labels to use ('skills' or 'predicates').

    Returns:
        A new DemoData instance with the extracted segment.
    """
    if label_type == "predicates":
        return get_data_segment_predicates(segment_labels, demo_data, predicate_map, exact_match)
    elif label_type == "skills":
        return get_data_segment_skills(segment_labels, demo_data, skill_set)
    else:
        raise ValueError("Invalid label_type. Must be 'predicates' or 'skills'.")


def get_data_segment_predicates(
    segment_labels: Union[List[str], str],
    demo_data: DemoData,
    predicate_map: Dict[str, int],
    exact_match: bool = False,
) -> DemoData:
    """
    Retrieves data segments where specific predicates are active.

    Args:
        segment_labels: The predicates defining the segment.
        demo_data: The demo data to process.
        predicate_map: Predicate name to indices dictionary.
        exact_match: If True, requires exact predicate matching.

    Returns:
        A new DemoData instance with the extracted segment.
    """
    world_cameras = demo_data.camera_choices
    if isinstance(segment_labels, str):
        segment_labels = [segment_labels]

    desired_labels_one_hot = multi_predicate_one_hot(segment_labels, predicate_map)
    predicate_labels = demo_data.labels.predicate_labels

    if exact_match:
        matches = np.all(predicate_labels == desired_labels_one_hot, axis=1)
    else:
        matches = np.all(predicate_labels[:, desired_labels_one_hot == 1] == 1, axis=1)
    matching_indices = np.where(matches)[0]

    if matching_indices.size == 0:
        print(f"No matching segments found for predicates '{segment_labels}'.")
        return DemoData()

    segment_demo_data = DemoData()
    segment_demo_data.demo_path = demo_data.demo_path
    segment_demo_data.demo_name = demo_data.demo_name
    segment_demo_data.camera_choices = world_cameras
    segment_demo_data.max_timesteps = len(matching_indices)
    segment_demo_data._is_lerobot = demo_data.is_lerobot()
    segment_demo_data._episode_index = demo_data.get_episode_index()
    
    segment_demo_data.robot_state = RobotStateData(
        observation_state=demo_data.robot_state.observation_state[matching_indices],
        action=demo_data.robot_state.action[matching_indices],
        timestamps=demo_data.robot_state.timestamps[matching_indices],
    )
    
    # Extract world state data with safe indexing
    segment_demo_data.world_state = WorldStateData(
        keypoint_idxs=demo_data.world_state.keypoint_idxs,
        workspace_args=demo_data.world_state.workspace_args,
        world_state_timestamps=demo_data.world_state.world_state_timestamps[matching_indices],
        extrinsics_data=_safe_index_dict(demo_data.world_state.extrinsics_data, matching_indices, world_cameras),
        intrinsics_data=_safe_index_dict(demo_data.world_state.intrinsics_data, matching_indices, world_cameras),
        rgb_data=_safe_index_dict(demo_data.world_state.rgb_data, matching_indices, world_cameras),
        depth_data=_safe_index_dict_nullable(demo_data.world_state.depth_data, matching_indices, world_cameras),
    )
    segment_demo_data.labels = LabelData(
        predicate_labels=demo_data.labels.predicate_labels[matching_indices],
        skill_labels=demo_data.labels.skill_labels[matching_indices],
    )
    segment_demo_data.metadata = demo_data.metadata
    segment_demo_data.annotation_groundtruth = demo_data.annotation_groundtruth

    return segment_demo_data


def get_data_segment_skills(
    segment_label: Union[List[str], str],
    demo_data: DemoData,
    skill_set: Dict[str, List[str]],
) -> DemoData:
    """
    Retrieves data segments where a specific skill is being executed or its goal is achieved.

    Args:
        segment_label: The skill to match.
        demo_data: The demo data to process.
        skill_set: Skill set dictionary.

    Returns:
        A new DemoData instance with the extracted segment.
    """
    world_cameras = demo_data.camera_choices
    
    # Augment the skill_set
    augmented_skill_set = {}
    for skill in skill_set:
        augmented_skill_set["executing_" + skill] = skill_set[skill]
        augmented_skill_set[skill + "_goalstep"] = skill_set[skill]

    segment_label = segment_label if isinstance(segment_label, str) else segment_label[0]
    segment_executing_label = "executing_" + segment_label
    segment_goal_label = segment_label + "_goalstep"

    desired_label_one_hot_1 = skill_to_one_hot(segment_executing_label, augmented_skill_set)
    desired_label_one_hot_2 = skill_to_one_hot(segment_goal_label, augmented_skill_set)

    skill_labels = demo_data.labels.skill_labels

    matching_indices_1 = find_matching_indices_skills(skill_labels, desired_label_one_hot_1)
    matching_indices_2 = find_matching_indices_skills(skill_labels, desired_label_one_hot_2)
    matching_indices = np.concatenate((matching_indices_1, matching_indices_2))

    if matching_indices.size == 0:
        print(f"No matching segments found for skill '{segment_label}'.")
        return DemoData()

    segment_demo_data = DemoData()
    segment_demo_data.demo_path = demo_data.demo_path
    segment_demo_data.demo_name = demo_data.demo_name
    segment_demo_data.camera_choices = world_cameras
    segment_demo_data.max_timesteps = len(matching_indices)
    segment_demo_data._is_lerobot = demo_data.is_lerobot()
    segment_demo_data._episode_index = demo_data.get_episode_index()
    
    segment_demo_data.robot_state = RobotStateData(
        observation_state=demo_data.robot_state.observation_state[matching_indices],
        action=demo_data.robot_state.action[matching_indices],
        timestamps=demo_data.robot_state.timestamps[matching_indices],
    )
    
    # Extract world state data with safe indexing
    segment_demo_data.world_state = WorldStateData(
        keypoint_idxs=demo_data.world_state.keypoint_idxs,
        workspace_args=demo_data.world_state.workspace_args,
        world_state_timestamps=demo_data.world_state.world_state_timestamps[matching_indices],
        extrinsics_data=_safe_index_dict(demo_data.world_state.extrinsics_data, matching_indices, world_cameras),
        intrinsics_data=_safe_index_dict(demo_data.world_state.intrinsics_data, matching_indices, world_cameras),
        rgb_data=_safe_index_dict(demo_data.world_state.rgb_data, matching_indices, world_cameras),
        depth_data=_safe_index_dict_nullable(demo_data.world_state.depth_data, matching_indices, world_cameras),
    )
    segment_demo_data.labels = LabelData(
        predicate_labels=demo_data.labels.predicate_labels[matching_indices],
        skill_labels=demo_data.labels.skill_labels[matching_indices],
    )
    segment_demo_data.metadata = demo_data.metadata
    segment_demo_data.annotation_groundtruth = demo_data.annotation_groundtruth

    return segment_demo_data


def _safe_index_dict(data_dict: Dict, indices: np.ndarray, cameras: List[str]) -> Dict[str, np.ndarray]:
    """Safely index into a dictionary of arrays."""
    result = {}
    for cam in cameras:
        try:
            result[cam] = data_dict[cam][indices]
        except (IndexError, TypeError, KeyError):
            result[cam] = np.array([])
    return result


def _safe_index_dict_nullable(data_dict: Dict, indices: np.ndarray, cameras: List[str]) -> Dict[str, np.ndarray | None]:
    """Safely index into a dictionary of arrays, handling None values."""
    result = {}
    for cam in cameras:
        val = data_dict.get(cam) if isinstance(data_dict, dict) else None
        if val is not None:
            try:
                result[cam] = val[indices]
            except (IndexError, TypeError):
                result[cam] = None
        else:
            result[cam] = None
    return result

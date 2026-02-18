# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.
"""
High-Level Description:
Provides utility functions for a data annotation application.
"""

from __future__ import annotations

import base64
import functools
import json
import operator
import os
from typing import Any, Dict, List, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from openai import OpenAI
from utils.demodata_classes import DemoData, PredicateClassificationList
from utils.segment_utils import create_predicate_timestep_labels, one_hot_to_predicate_list


def normalize_depth_image(depth_img: np.ndarray, colormap: str = "gray") -> np.ndarray:
    """
    Normalizes a depth image to the [0, 255] range and applies a colormap.

    Args:
        depth_img (np.ndarray): The depth image to normalize.
        colormap (str, optional): The colormap to apply. Defaults to "gray".

    Returns:
        np.ndarray: The normalized and colored depth image.
    """
    min_val = np.min(depth_img)
    max_val = np.max(depth_img)
    normalized_depth = (depth_img - min_val) / (max_val - min_val)

    cmap = plt.get_cmap(colormap)
    colored_depth_img = cmap(normalized_depth)

    colored_depth_img_rgb = (colored_depth_img[:, :, :3] * 255).astype(np.uint8)

    return colored_depth_img_rgb


def convert_vlm_response_to_demo_annotation(
    vlm_response: dict[Any, Any] | list[dict[Any, Any]],
) -> Dict[int, List[str]]:
    """
    Converts the VLM response to a demo annotation dictionary.

    Args:
        vlm_response (dict[Any, Any] | list[dict[Any, Any]]): The response from the VLM.

    Returns:
        Dict[int, List[str]]: A dictionary mapping frame indices to true predicates.
    """
    return {res["frame_idx"]: res["true_predicates"] for res in vlm_response}


def show_frame(
    demo_data: DemoData,
    frame: int,
    predicate_list: List[str],
    selected_demo: str,
    use_styling: bool = True,
    show_false_predicates: bool = True,
) -> None:
    """
    Displays images and information for a specific frame using a table-like layout.

    Args:
        demo_data (DemoData): The demo data object containing all necessary data.
        frame (int): The frame index to display.
        predicate_list (List[str]): List of all possible predicates.
        selected_demo (str): Name of the selected demo.
        use_styling (bool, optional): Whether to use styling in the display. Defaults to True.
        show_false_predicates (bool, optional): Whether to show false predicates. Defaults to True.
    """
    # Get LeRobot metadata
    robot_type = demo_data.metadata.get("robot_type", "unknown")
    fps = demo_data.metadata.get("fps", "?")
    episode_idx = demo_data.metadata.get("episode_index", "?")
    total_frames = demo_data.max_timesteps
    
    st.markdown(
        f"""
        <div style="text-align:center; padding: 10px; margin-bottom: 10px;">
            <h5 style="color: inherit; font-size: 20px; margin-bottom: 5px;">{selected_demo}</h5>
            <span style="color: #aaa; font-size: 13px;">
                Robot: <strong>{robot_type}</strong> &nbsp;|&nbsp; 
                FPS: <strong>{fps}</strong> &nbsp;|&nbsp; 
                Frames: <strong>{total_frames}</strong>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    num_cameras = len(demo_data.camera_choices)
    if num_cameras == 1:
        cols = st.columns(3)
    else:
        cols = st.columns(num_cameras)

    for idx, camera in enumerate(demo_data.camera_choices):
        try:
            rgb_img = demo_data.world_state.rgb_data[camera][frame]
        except (IndexError, TypeError):
            rgb_img = None
        try:
            depth_data = demo_data.world_state.depth_data.get(camera)
            if depth_data is not None:
                depth_img = depth_data[frame]
                normalized_depth_img = normalize_depth_image(depth_img)
            else:
                normalized_depth_img = None
        except (IndexError, TypeError, AttributeError):
            normalized_depth_img = None
        if num_cameras == 1:
            temp_idx = idx + 1  # Center single camera in middle column
        else:
            temp_idx = idx
        with cols[temp_idx]:
            if rgb_img is not None:
                st.image(rgb_img, caption=f"RGB - {camera} (Frame {frame})", width="stretch")
            if normalized_depth_img is not None:
                st.image(normalized_depth_img, caption=f"Depth - {camera} (Frame {frame})", width="stretch")

    # Get LeRobot metadata for better display
    state_names = demo_data.metadata.get("state_names", None)
    robot_type = demo_data.metadata.get("robot_type", "unknown")
    
    # Get observation state and action from robot_state
    try:
        obs_state = demo_data.robot_state.observation_state[frame]
    except (IndexError, TypeError):
        obs_state = None
    
    try:
        action = demo_data.robot_state.action[frame]
    except (IndexError, TypeError):
        action = None

    if use_styling:
        # Build observation state display
        if obs_state is not None:
            obs_vals = " ".join([f"{v:.3f}" for v in obs_state])
            obs_display = f"[ {obs_vals} ]"
        else:
            obs_display = "N/A"
        
        # Build action display
        if action is not None:
            action_vals = " ".join([f"{v:.3f}" for v in action])
            action_display = f"[ {action_vals} ]"
        else:
            action_display = "N/A"
        
        st.markdown(
            f"""
        <div style='display: flex; flex-direction: row; gap: 20px; margin-top: 20px;'>
            <div style='flex: 1;border: 1px solid #b0c4de;padding: 10px;border-radius: 6px;
            background-color: rgba(176, 196, 222, 0.1);'>
                <h5 style="text-align:center; color: #6eb5ff; font-size: 18px;">Observation State</h5>
                <p style="text-align:center; font-weight: bold; font-size: 12px; color: inherit;">{obs_display}</p>
            </div>
            <div style='flex: 1; border: 1px solid #f0ad4e; padding: 10px; border-radius: 6px;
            background-color: rgba(240, 173, 78, 0.1);'>
                <h5 style="text-align:center; color: #f0ad4e; font-size: 18px;">Action</h5>
                <p style="text-align:center; font-weight: bold; font-size: 12px; color: inherit;">{action_display}</p>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
        
        # Expandable detailed view with motor names
        if state_names and obs_state is not None:
            with st.expander("View Detailed States"):
                col1, col2 = st.columns(2)
                
                # Group by arm for bimanual robots
                left_obs = {}
                right_obs = {}
                other_obs = {}
                for i, name in enumerate(state_names):
                    val = obs_state[i]
                    clean_name = name.replace(".pos", "").replace("_", " ")
                    if "left" in name.lower():
                        left_obs[clean_name.replace("left ", "")] = val
                    elif "right" in name.lower():
                        right_obs[clean_name.replace("right ", "")] = val
                    else:
                        other_obs[clean_name] = val
                
                with col1:
                    st.markdown("**Observation State**")
                    if left_obs and right_obs:
                        st.caption("Left Arm")
                        for name, val in left_obs.items():
                            st.text(f"{name}: {val:.4f}")
                        st.caption("Right Arm")
                        for name, val in right_obs.items():
                            st.text(f"{name}: {val:.4f}")
                    else:
                        for name, val in {**left_obs, **right_obs, **other_obs}.items():
                            st.text(f"{name}: {val:.4f}")
                
                with col2:
                    st.markdown("**Action (Commanded)**")
                    if action is not None:
                        if left_obs and right_obs:
                            st.caption("Left Arm")
                            for i, (name, _) in enumerate(left_obs.items()):
                                if i < len(action) // 2:
                                    st.text(f"{name}: {action[i]:.4f}")
                            st.caption("Right Arm")
                            for i, (name, _) in enumerate(right_obs.items()):
                                idx = len(action) // 2 + i
                                if idx < len(action):
                                    st.text(f"{name}: {action[idx]:.4f}")
                        else:
                            for i, val in enumerate(action):
                                name = state_names[i] if i < len(state_names) else f"dim_{i}"
                                st.text(f"{name}: {val:.4f}")

        skill_done = demo_data.annotation_groundtruth.get(str(frame), "None")
        false_predicates = [predicate for predicate in predicate_list if predicate not in skill_done]
        if skill_done != "None":
            st.markdown(
                """
            <h5 style="text-align:center; color: inherit; font-size: 20px; padding-top: 15px;">Annotations</h5>
            """,
                unsafe_allow_html=True,
            )

            true_annotations_html = "<div style='display: flex; flex-wrap: wrap; gap: 10px; justify-content: center;'>"
            for skill in skill_done:
                true_annotations_html += f"""
                <div style='border: 2px solid green;padding: 5px 10px;border-radius: 5px;color: green;
                background-color: rgba(0, 255, 0, 0.1); text-align: center; margin-bottom: 10px;'>{skill}</div>
                """
            true_annotations_html += "</div>"

            true_annotations_html = true_annotations_html.replace("\n", "")
            st.markdown(true_annotations_html, unsafe_allow_html=True)
            show_false_predicates = st.checkbox("Show False Predicates")

            if show_false_predicates:
                false_annotations_html = (
                    "<div style='display: flex; flex-wrap: wrap; gap: 10px; justify-content: center;'>"
                )
                for skill in false_predicates:
                    false_annotations_html += f"""
                    <div style='border: 2px solid red;padding: 5px 10px;border-radius: 5px;color: red;
                    background-color: rgba(255, 0, 0, 0.1); text-align: center; margin-bottom: 10px;'>{skill}</div>
                    """
                false_annotations_html += "</div>"

                false_annotations_html = false_annotations_html.replace("\n", "")
                st.markdown(false_annotations_html, unsafe_allow_html=True)
        else:
            st.markdown(
                """
            <h5 style="text-align:center; color: inherit; font-size: 20px; padding-top: 15px;">
            No annotations for this frame</h5>
            """,
                unsafe_allow_html=True,
            )
    else:
        # Non-styled fallback display
        if obs_state is not None:
            st.write(f"Observation State: {[f'{v:.3f}' for v in obs_state]}")
        else:
            st.write("Observation State: N/A")
        
        if action is not None:
            st.write(f"Action: {[f'{v:.3f}' for v in action]}")
        else:
            st.write("Action: N/A")

        st.write("Annotations:")
        false_predicates = [predicate for predicate in predicate_list if predicate not in skill_done]
        skill_done = demo_data.annotation_groundtruth.get(str(frame), "None")
        if skill_done != "None":
            annotations_html = "<div style='display: flex; flex-wrap: wrap; gap: 10px'>"
            for skill in skill_done:
                annotations_html += f"""
                <div style='border: 2px solid green;padding: 5px 10px;border-radius: 5px;color: green;
                background-color: rgba(0, 255, 0, 0.1); text-align: center; margin-bottom: 10px;'>{skill}</div>
                """
            annotations_html += "</div></div></div>"
            annotations_html = annotations_html.replace("\n", "")
            st.markdown(annotations_html, unsafe_allow_html=True)
        else:
            st.write("No annotations for this frame")


def generate_vlm_annotations(
    demo_data: DemoData,
    openai_client: OpenAI,
    model: str,
    use_structured_output: bool,
    skip_value: int,
    selected_camera: str,
    system_prompt: str,
    in_context_prompt: str,
    only_keyframes_subprompt: str,
    all_frames_subprompt: str,
    DEMO_PATH: str,
    INCONTEXT_EXAMPLES_PATH: str,
    extraction_type: str = "all_frames",
) -> Dict[int, List[str]]:
    """
    Generate VLM annotations with in-context examples.

    Args:
        demo_data (DemoData): The demo data object containing all necessary data.
        openai_client (OpenAI): The OpenAI client instance.
        model (str): The llm model to use for generation.
        use_structured_output (bool): Whether to use structured output from the llm.
        skip_value (int): The frame skip value.
        selected_camera (str): The selected camera.
        system_prompt (str): The system prompt.
        in_context_prompt (str): The in-context prompt.
        only_keyframes_subprompt (str): Subprompt for key frames.
        all_frames_subprompt (str): Subprompt for all frames.
        DEMO_PATH (str): Path to the demos.
        INCONTEXT_EXAMPLES_PATH (str): Path to in-context examples.
        extraction_type (str, optional): The extraction type. Defaults to "all_frames".

    Returns:
        Dict[int, List[str]]: The generated annotations.
    """
    annotation_groundtruth = {}
    base64Frames: dict = {}

    if selected_camera == "all_cameras":
        for camera in demo_data.camera_choices:
            base64Frames[camera] = []
            temp_selected_camera = camera
            for frame_img in demo_data.world_state.rgb_data[camera]:
                frame_img_rgb = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
                _, buffer = cv2.imencode(".jpg", frame_img_rgb)
                base64Frames[camera].append(base64.b64encode(buffer).decode("utf-8"))
        total_frames = sum(len(base64Frames[camera]) for camera in demo_data.camera_choices)
        st.write(
            f"""{total_frames}
            frames from all_cameras read || {len(base64Frames[temp_selected_camera])} from each camera.
            """
        )
    else:
        base64Frames[selected_camera] = []
        temp_selected_camera = selected_camera
        for frame_img in demo_data.world_state.rgb_data[selected_camera]:
            frame_img_rgb = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
            _, buffer = cv2.imencode(".jpg", frame_img_rgb)
            base64Frames[selected_camera].append(base64.b64encode(buffer).decode("utf-8"))
        st.write(f"{len(base64Frames[selected_camera])} frames from {selected_camera} read.")

    incontext_path = os.path.join(INCONTEXT_EXAMPLES_PATH, "incontext_example")
    with open(f"{incontext_path}.json") as f:
        incontext_dict = json.load(f)

    subprompt_choice = only_keyframes_subprompt if extraction_type == "key_frames" else all_frames_subprompt

    PROMPT_MESSAGES = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                in_context_prompt,
                *functools.reduce(
                    operator.iadd,
                    (
                        [
                            {"type": "text", "text": f"frame_idx: {frame_idx}"},
                            {
                                "type": "text",
                                "text": f"true_predicates: {incontext_dict[frame_idx]['true_predicates']}",
                            },
                            {
                                "type": "text",
                                "text": f"false_predicates: {incontext_dict[frame_idx]['false_predicates']}",
                            },
                            {"type": "text", "text": "camera_views:"},
                            *[
                                {
                                    "type": "image",
                                    "image": incontext_dict[frame_idx]["cameraviews_base64"][i],
                                    "resize": 768,
                                }
                                for i in range(len(incontext_dict[frame_idx]["cameraviews_base64"]))
                            ],
                        ]
                        for frame_idx in incontext_dict.keys()
                    ),
                    [],
                ),
            ],
        },
        {
            "role": "user",
            "content": [
                subprompt_choice,
                *functools.reduce(
                    operator.iadd,
                    (
                        [
                            {"type": "text", "text": f"frame_idx: {frame_idx}"},
                            {"type": "text", "text": "camera_views:"},
                            *[
                                {"image": base64Frames[camera][frame_idx], "resize": 768}
                                for camera in base64Frames.keys()
                            ],
                        ]
                        for frame_idx in range(0, len(base64Frames[temp_selected_camera]), skip_value)
                    ),
                    [],
                ),
            ],
        },
    ]

    st.write(
        f"Constructed {extraction_type} prompt message || Skip_value: {skip_value}\n || Sending request to {model}"
    )

    with open(f"{demo_data.demo_path}/prompt_message.json", "w") as f:
        json.dump(PROMPT_MESSAGES, f)

    with st.spinner(f"Generating annotations for {demo_data.demo_name}, {selected_camera} ..."):
        params = {
            "model": model,
            "messages": PROMPT_MESSAGES,
        }
        result, all_responses = handle_llm_response(openai_client, params, structured_output=use_structured_output)
        print("\nFinal result:", result)
        print("All responses:", all_responses)

        annotation_groundtruth = convert_vlm_response_to_demo_annotation(result)

        llm_response_save_path = f"{demo_data.demo_path}/llm_response.txt"
        with open(llm_response_save_path, "w") as f:
            f.write(str(all_responses))

        demo_data.annotation_groundtruth = annotation_groundtruth

        save_annotations(demo_data)

    st.success("Annotation generation completed.")
    return annotation_groundtruth


def save_incontext_annotations(
    demo_data: DemoData,
    filename: str,
    selected_camera: str,
    predicate_list: List[str],
) -> None:
    """
    Save the annotations as in-context learning examples.

    Args:
        demo_data (DemoData): The demo data object containing all necessary data.
        filename (str): The filename to save the annotations to.
        selected_camera (str): The selected camera.
        predicate_list (List[str]): List of all possible predicates.
    """
    clean_empty_keys(demo_data.annotation_groundtruth)

    annotation_groundtruth_sorted = dict(
        sorted(demo_data.annotation_groundtruth.items(), key=lambda item: int(item[0]))
    )
    incontext_dict = {}
    for frame_idx in annotation_groundtruth_sorted.keys():
        true_predicates = annotation_groundtruth_sorted[frame_idx]
        false_predicates = [
            predicate for predicate in predicate_list if predicate not in annotation_groundtruth_sorted[frame_idx]
        ]
        frame_views = []
        if selected_camera == "all_cameras":
            for camera in demo_data.camera_choices:
                frame_img = demo_data.world_state.rgb_data[camera][int(frame_idx)]
                frame_img_rgb = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
                _, buffer = cv2.imencode(".jpg", frame_img_rgb)
                frame_base64 = base64.b64encode(buffer).decode("utf-8")
                frame_views.append(frame_base64)
        else:
            frame_img = demo_data.world_state.rgb_data[selected_camera][int(frame_idx)]
            frame_img_rgb = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
            _, buffer = cv2.imencode(".jpg", frame_img_rgb)
            frame_base64 = base64.b64encode(buffer).decode("utf-8")
            frame_views.append(frame_base64)

        incontext_dict[frame_idx] = {
            "true_predicates": true_predicates,
            "false_predicates": false_predicates,
            "cameraviews_base64": frame_views,
        }

    save_path = f"{filename}.json"

    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))

    with open(save_path, "w") as fp:
        json.dump(incontext_dict, fp)

    st.sidebar.success(f"Saved to {save_path}")


def save_annotations(demo_data: DemoData, predicate_map: Dict[str, int] | None = None, dense: bool = False) -> None:
    """
    Save the updated annotation_groundtruth to a JSON file.
    
    Supports both HDF5 (original) and LeRobot dataset formats.

    Args:
        demo_data (DemoData): The demo data object containing all necessary data.
        predicate_map (Dict[str, int], optional): The dictionary of predicate names and indexes. Defaults to None.
        dense (bool, optional): Whether to save dense annotations. Defaults to False.
    """
    from pathlib import Path

    annotation_groundtruth = demo_data.annotation_groundtruth
    demo_path = demo_data.demo_path
    is_lerobot = demo_data.is_lerobot()

    clean_empty_keys(annotation_groundtruth)

    annotation_groundtruth_sorted = dict(sorted(annotation_groundtruth.items(), key=lambda item: int(item[0])))
    
    if dense:
        predicate_labels, updated_robot_state, updated_world_state = create_predicate_timestep_labels(
            demo_data.max_timesteps,
            annotation_groundtruth_sorted,
            predicate_map,
            demo_data.robot_state,
            demo_data.world_state,
            goal_buffer=0,
            world_cameras=demo_data.camera_choices,
        )

        # Human-readable labels (list of predicate names per frame)
        predicate_labels_dict = {}
        for idx, label in enumerate(predicate_labels):
            predicate_labels_dict[str(idx)] = one_hot_to_predicate_list(label, predicate_map)
        
        # Numeric vectors (multi-hot per frame)
        predicate_labels_vector_dict = {}
        for idx, label in enumerate(predicate_labels):
            predicate_labels_vector_dict[str(idx)] = label.tolist()
        
        # Compute task progress (linear 0.0 to 1.0 based on position in episode)
        num_frames = len(predicate_labels)
        task_progress = np.linspace(0, 1, num_frames)
        task_progress_dict = {
            str(idx): float(progress)
            for idx, progress in enumerate(task_progress)
        }

        if is_lerobot:
            # Save to LeRobot annotations directory
            from utils.lerobot_adapter import save_dense_labels
            episode_idx = demo_data.get_episode_index()
            save_dense_labels(
                Path(demo_path),
                episode_idx,
                predicate_labels_dict,
                {},  # Empty skill labels for now
                predicate_labels_vector=predicate_labels_vector_dict,
                task_progress=task_progress_dict,
                predicate_index_map=predicate_map,
            )
            save_path = f"{demo_path}/meta/annotations/dense/episode_{episode_idx}.json"
        else:
            # Original HDF5 format - save both labels and vectors
            save_path = f"{demo_path}/predicate_labels.json"
            with open(save_path, "w") as fp:
                json.dump({
                    "predicate_labels": predicate_labels_dict,
                    "predicate_labels_vector": predicate_labels_vector_dict,
                    "task_progress": task_progress_dict,
                    "predicate_index_map": predicate_map,
                }, fp, indent=2)

        st.sidebar.success(f"Dense annotations saved to {save_path}")

    else:
        if is_lerobot:
            # Save sparse annotations to LeRobot format
            from utils.lerobot_adapter import save_sparse_annotation
            episode_idx = demo_data.get_episode_index()
            save_sparse_annotation(
                Path(demo_path),
                episode_idx,
                annotation_groundtruth_sorted,
            )
            save_path = f"{demo_path}/meta/annotations/sparse/episode_{episode_idx}.json"
        else:
            # Original HDF5 format
            save_path = f"{demo_path}/demo_annotation.json"
            with open(save_path, "w") as fp:
                json.dump(annotation_groundtruth_sorted, fp)

        st.sidebar.success(f"Sparse annotations saved to {save_path}")


def clean_empty_keys(annotation_groundtruth: Dict[str, List[str]]) -> None:
    """
    Remove keys with empty arrays from annotation_groundtruth.

    Args:
        annotation_groundtruth (Dict[str, List[str]]): The annotations to clean.
    """
    keys_to_remove = [key for key, value in annotation_groundtruth.items() if not value]
    for key in keys_to_remove:
        del annotation_groundtruth[key]


def get_previous_keyframe(current_frame: int, key_timesteps: List[int]) -> int:
    """
    Get the previous keyframe before the current frame.

    Args:
        current_frame (int): The current frame index.
        key_timesteps (List[int]): List of keyframe indices.

    Returns:
        int: The index of the previous keyframe.
    """
    prev_keys = [k for k in key_timesteps if k < current_frame]
    return max(prev_keys) if prev_keys else current_frame


def get_next_keyframe(current_frame: int, key_timesteps: List[int]) -> int:
    """
    Get the next keyframe after the current frame.

    Args:
        current_frame (int): The current frame index.
        key_timesteps (List[int]): List of keyframe indices.

    Returns:
        int: The index of the next keyframe.
    """
    next_keys = [k for k in key_timesteps if k > current_frame]
    return min(next_keys) if next_keys else current_frame


def parse_multiple_json_objects(full_response: str) -> List[Dict]:
    """
    Parse multiple JSON objects from a string.

    Args:
        full_response (str): The string containing multiple JSON objects.

    Returns:
        List[Dict]: A list of parsed JSON objects.
    """
    try:
        full_response = full_response.replace("```json", "").replace("```", "").strip()
        json_objects = full_response.split("\n\n")
        final_responses = [json.loads(obj) for obj in json_objects if obj]

        return final_responses
    except json.JSONDecodeError as json_err:
        print(f"Error parsing JSON response: {json_err}")
        return []


def handle_llm_response(
    client: OpenAI, params: Dict[str, Any], structured_output: bool = False
) -> Tuple[Union[Dict, List[Dict]], List[Dict]]:
    """
    Handles the OpenAI response, checking for length finish_reason and continuing if necessary.

    Args:
        client (OpenAI): The OpenAI client instance.
        params (Dict): Parameters for the OpenAI API call.
        structured_output (bool, optional): Whether to use structured output. Defaults to False.

    Returns:
        Tuple[Union[Dict, List[Dict]], List[Dict]]: The final result and all responses.
    """
    full_response = ""
    all_responses = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_token_count = 0
    number_runs = 0

    while True:
        try:
            number_runs += 1
            if structured_output:
                params["response_format"] = PredicateClassificationList
                llm_response = client.beta.chat.completions.parse(**params)
                raw_res = llm_response
                response = llm_response.choices[0].message.parsed
                params["messages"].append({"role": "assistant", "content": response})
            else:
                llm_response = client.chat.completions.create(**params)
                raw_res = llm_response
                response = llm_response.choices[0].message.content
                params["messages"].append({"role": "assistant", "content": response})

            full_response += response
            all_responses.append(raw_res)

            usage = raw_res.usage
            prompt_tokens = usage.prompt_tokens
            total_tokens = usage.total_tokens
            completion_tokens = usage.completion_tokens
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            total_token_count += total_tokens

            st.write(
                f"""Run:{number_runs} || Prompt tokens: {prompt_tokens}
                || Completion tokens: {completion_tokens} || Total tokens: {total_tokens}"""
            )

            finish_reason = llm_response.choices[0].finish_reason
            if finish_reason != "length":
                print("\nTask Completed!")
                break

            st.write(f"Response cutoff || Finish reason is {finish_reason} || Continuing...")

            params["messages"].append({"role": "user", "content": "Please continue from exactly where you left off."})

        except Exception as e:
            st.error(f"Error handling response: {e}")
            break

    st.write(
        f"""Runs: {number_runs} || Total prompt tokens: {total_prompt_tokens}
        || Total completion tokens: {total_completion_tokens} || Total token count: {total_token_count}"""
    )

    if structured_output:
        return response.dict()["result"], all_responses

    return parse_multiple_json_objects(full_response), all_responses

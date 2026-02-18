# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

"""
High-Level Description:
Provides utility functions for the data viewer application,
including data loading, segment extraction, and visualization.
"""

from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from utils.demodata_classes import DemoData
from utils.segment_utils import one_hot_to_predicate_list, one_hot_to_skill


def update_frame() -> None:
    """
    Updates the current frame in the Streamlit session state based on the frame slider.
    """
    st.session_state.current_frame = st.session_state.frame_slider


def visualize_demo_data(
    demo_data: DemoData,
    predicate_symbol_map: Dict[str, Tuple[str] | str],
    skill_symbol_map: Dict[str, np.ndarray],
    frame: int,
    label_type: str = "predicates",
    predicate_map: Dict[str, int] | None = None,
) -> None:
    """
    Visualizes the demonstration data for a specific frame.

    Args:
        demo_data (DemoData): The demonstration data to visualize.
        predicate_symbol_map (Dict[str, Tuple[str]]): Mapping of predicate symbols to combinations.
        skill_symbol_map (Dict[str, np.ndarray]): Mapping of skill symbols to one hot encoding.
        frame (int): Frame number to visualize.
        label_type (str): Type of labels ('predicates' or 'skills').
        predicate_map (Dict[str, int]): Mapping of predicate names to indices.
    """
    workspace_cameras = demo_data.camera_choices
    demo_images = []
    for camera in workspace_cameras:
        demo_images.append(demo_data.world_state.rgb_data[f"{camera}"][frame])

    # data_idx_timesteps = demo_data.max_timesteps 
    data_idx_timesteps = demo_data.world_state.rgb_data[workspace_cameras[0]].shape[0]
    cmap = plt.get_cmap("tab20", 20)  # Use tab20 colormap for consistent colors
    color_map = {}

    # Select the appropriate labels and symbol map based on label_type
    if label_type == "predicates":
        Y_labels = demo_data.labels.predicate_labels
        symbol_map = predicate_symbol_map
        label_set = predicate_map

    elif label_type == "skills":
        Y_labels = demo_data.labels.skill_labels
        skill_names = list(skill_symbol_map.keys())
        symbol_map = {f"S{i+1}": skill for i, skill in enumerate(skill_names)}
        label_set = {key: idx for idx, key in enumerate(skill_symbol_map.keys())}

    else:
        raise ValueError("Invalid label_type. Must be 'predicates' or 'skills'.")

    # Create a mapping from short symbols to colors
    # For skills: executing (odd S numbers) gets lighter color, goalstep (even S numbers) gets deeper color
    for i, short_symbol in enumerate(symbol_map):
        if label_type == "skills":
            # Swap colors: executing (i=0,2,4) gets i+1 color (lighter), goalstep (i=1,3,5) gets i-1 color (deeper)
            if i % 2 == 0:  # executing (S1, S3, S5)
                color_map[short_symbol] = cmap((i + 1) % cmap.N)  # lighter
            else:  # goalstep (S2, S4, S6)
                color_map[short_symbol] = cmap((i - 1) % cmap.N)  # deeper
        else:
            color_map[short_symbol] = cmap(i % cmap.N)

    if "No Skill" not in symbol_map:
        symbol_map["No Skill"] = "No Skill"
    if "No Skill" not in color_map:
        color_map["No Skill"] = "black"

    # Retrieve the active label for the current frame
    if label_type == "predicates":
        active_predicates = one_hot_to_predicate_list(Y_labels[frame], label_set)
        active_symbol = next((key for key, val in symbol_map.items() if val == tuple(active_predicates)), "Unknown")
        label_info = f"Active predicates: {active_predicates} ({active_symbol})"

    elif label_type == "skills":
        active_skill = one_hot_to_skill(Y_labels[frame], label_set)
        if active_skill is not None:
            active_symbol = next((key for key, val in symbol_map.items() if val == active_skill), "Unknown")
        else:
            active_skill = "No Skill"
            active_symbol = "No Skill"
        label_info = f"Active skill: {active_skill} ({active_symbol})"

    # Get LeRobot metadata
    robot_type = demo_data.metadata.get("robot_type", "unknown")
    fps = demo_data.metadata.get("fps", "?")
    state_names = demo_data.metadata.get("state_names", None)
    
    st.markdown(
        f"""
    <div style="text-align: center; font-size: 16px; margin-bottom: 15px;">
        <strong>Demo {demo_data.demo_name} ||  Timestep: {frame}</strong><br>
        <span style="color: #aaa; font-size: 13px;">
            Robot: <strong>{robot_type}</strong> &nbsp;|&nbsp; 
            FPS: <strong>{fps}</strong> &nbsp;|&nbsp; 
            Frames: <strong>{data_idx_timesteps}</strong>
        </span><br>
        <span>One-hot label: {Y_labels[frame]}</span><br>
        <span>{label_info}</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    num_cameras = len(workspace_cameras)
    if num_cameras == 1:
        cols = st.columns(3)
    else:
        cols = st.columns(num_cameras)
    # Display the RGB images from all cameras
    for idx, camera in enumerate(workspace_cameras):
        if num_cameras == 1:
            temp_idx = idx + 1  # Center single camera in middle column
        else:
            temp_idx = idx
        with cols[temp_idx]:
            rgb_img = demo_images[idx]
            st.image(rgb_img, caption=f"RGB - {camera} (Frame {frame})", width="stretch")
    
    # Display robot state info (Observation State + Action)
    try:
        obs_state = demo_data.robot_state.observation_state[frame]
    except (IndexError, TypeError):
        obs_state = None
    
    try:
        action = demo_data.robot_state.action[frame]
    except (IndexError, TypeError):
        action = None
    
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
    <div style='display: flex; flex-direction: row; gap: 20px; margin-top: 20px; margin-bottom: 20px;'>
        <div style='flex: 1;border: 1px solid #b0c4de;padding: 10px;border-radius: 6px;
        background-color: rgba(176, 196, 222, 0.1);'>
            <h5 style="text-align:center; color: #6eb5ff; font-size: 16px;">Observation State</h5>
            <p style="text-align:center; font-weight: bold; font-size: 11px; color: inherit;">{obs_display}</p>
        </div>
        <div style='flex: 1; border: 1px solid #f0ad4e; padding: 10px; border-radius: 6px;
        background-color: rgba(240, 173, 78, 0.1);'>
            <h5 style="text-align:center; color: #f0ad4e; font-size: 16px;">Action</h5>
            <p style="text-align:center; font-weight: bold; font-size: 11px; color: inherit;">{action_display}</p>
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
    
    fig, ax = plt.subplots(figsize=(18, 3))

    x_steps = np.arange(data_idx_timesteps)
    y_steps = np.ones(data_idx_timesteps)

    symbol_sequence = []
    color_sequence = []

    if label_type == "predicates":
        predicate_sequence = [
            tuple(one_hot_to_predicate_list(Y_labels[t], label_set)) for t in range(data_idx_timesteps)
        ]
        for predicates in predicate_sequence:
            symbol = next((key for key, val in symbol_map.items() if val == predicates), "Unknown")
            symbol_sequence.append(symbol)
            color_sequence.append(color_map.get(symbol, "black"))

    elif label_type == "skills":
        skill_sequence = [one_hot_to_skill(Y_labels[t], label_set) for t in range(data_idx_timesteps)]
        for skill in skill_sequence:
            if skill is not None:
                symbol = next((key for key, val in symbol_map.items() if val == skill), "Unknown")
            else:
                symbol = "No Skill"
            symbol_sequence.append(symbol)
            color_sequence.append(color_map.get(symbol, "black"))

    for i in range(data_idx_timesteps - 1):
        ax.plot(
            [x_steps[i], x_steps[i + 1]],
            [y_steps[i], y_steps[i + 1]],
            color=color_sequence[i],
            linewidth=20,
        )
    ax.axvline(x=frame, color="red", linestyle="--", linewidth=2)
    ax.set_title(f"{label_type.capitalize()} Over Time")
    ax.get_yaxis().set_visible(False)
    ax.set_xlabel("Time Step")

    unique_symbols = set(symbol_sequence)
    # Sort legend: S1, S2, S3... then "No Skill" at the end
    def sort_key(s):
        if s == "No Skill":
            return (1, 0)  # Put "No Skill" last
        elif s.startswith("S") and s[1:].isdigit():
            return (0, int(s[1:]))  # Sort by number
        elif s.startswith("P") and s[1:].isdigit():
            return (0, int(s[1:]))  # Sort P symbols by number too
        return (0, 999)
    sorted_symbols = sorted(unique_symbols, key=sort_key)
    legend_patches = [
        mpatches.Patch(color=color_map[symbol], label=symbol) for symbol in sorted_symbols if symbol != "Unknown"
    ]
    ax.legend(handles=legend_patches, loc="center left", bbox_to_anchor=(1, 0.5), ncol=1)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    st.pyplot(fig)

    display_symbol_to_combination_mapping(symbol_map)


def display_symbol_to_combination_mapping(symbol_map: Dict[str, Tuple[str] | str]) -> None:
    """
    Displays the Symbol-to-Combination Mapping.

    Args:
        symbol_map (Dict[str, Tuple[str] | str]): Mapping of symbols to predicate combinations or skill names.
    """
    st.markdown(
        """
    <h5 style="text-align:center; color: inherit; font-size: 20px; padding-top: 15px;">Symbol-to-Combination Mapping</h5>
    """,
        unsafe_allow_html=True,
    )

    symbol_to_combination_html = """
    <div style='border: 1px solid black; padding: 20px; border-radius: 10px'>
        <div style='display: flex; flex-wrap: wrap; gap: 10px; justify-content: center;'>
    """

    for short_symbol, full_combination in symbol_map.items():
        if isinstance(full_combination, tuple):
            full_combination_str = ", ".join(full_combination)
        else:
            full_combination_str = full_combination
        symbol_to_combination_html += f"""
        <div style='border: 2px solid #666; padding: 10px 15px; border-radius: 5px; color: inherit;'>
            <strong>{short_symbol}:</strong> {full_combination_str}
        </div>
        """

    symbol_to_combination_html += "</div></div>"
    symbol_to_combination_html = symbol_to_combination_html.replace("\n", "")
    st.markdown(symbol_to_combination_html, unsafe_allow_html=True)

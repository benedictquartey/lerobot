"""
Streamlit based data annotation tool for task demonstrations.

Main functionalities:
- Provides controls for demo selection, frame navigation, and annotation management.
- Allows manual and automated annotation of frames.
- Shows images, robot states, and annotations in the app.

Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.
"""

from __future__ import annotations

import argparse
import copy
import os

import streamlit as st
import yaml
from openai import OpenAI
from utils.annotator_app_utils import (
    clean_empty_keys,
    generate_vlm_annotations,
    get_next_keyframe,
    get_previous_keyframe,
    save_annotations,
    save_incontext_annotations,
    show_frame,
)
from utils.demodata_classes import DemoData, load_config
from utils.predicate_utils import generate_predicates_prompt

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Run Streamlit annotator app with a config file.")
parser.add_argument("--config_file", required=True, help="Path to the YAML config file.")
parser.add_argument("--enable_automation", action="store_true", default=False, help="Enable automated annotation.")
args = parser.parse_args()

# UI configurations
st.set_page_config(page_title="Skill Studio Annotator", page_icon=":bridge_at_night:", layout="wide")

# Load configuration
config = load_config(args.config_file)

# Load the prompts configuration (LLM prompts)
if args.enable_automation:
    if config.prompts_path is None:
        st.warning("Set PROMPTS_FILE in the config file. VLM annotation disabled.")
    else:
        with open(config.prompts_path, "r") as f:
            prompts_config = yaml.safe_load(f)
        SYSTEM_PROMPT = generate_predicates_prompt(config.pddl_domain_file, prompts_config["prompts"]["system_prompt"])
        INCONTEXT_PROMPT = prompts_config["prompts"]["incontext_prompt"]
        KEYFRAME_SUBPROMPT = prompts_config["prompts"]["keyframe_subprompt"]
        ALLFRAME_SUBPROMPT = prompts_config["prompts"]["allframe_subprompt"]
        try:
            openai_client = OpenAI()
        except Exception:
            st.warning("Set OPENAI_API_KEY env variable. VLM annotation disabled.")
            openai_client = None
        use_structured_output = False
else:
    st.warning("Automated annotation disabled. Run app with --enable_automation flag to enable.")

# Sidebar: Choose which demo to load
st.sidebar.subheader("Select Demo")
selected_demo = st.sidebar.selectbox("Choose a demo to load", config.demo_folders)
reload_button = st.sidebar.button("Reload Demo Data")

# Load data or reload based on button click
if reload_button or "loaded_demo" not in st.session_state or st.session_state.loaded_demo != selected_demo:
    # Load from LeRobot dataset
    episode_index = config.get_episode_index(selected_demo)
    demo_data = DemoData.from_lerobot(
        dataset_path=config.dataset_path,
        episode_index=episode_index,
        cameras=config.workspace_cameras,
    )
    
    # Store the loaded data in session state
    st.session_state.loaded_demo = selected_demo
    st.session_state.current_frame = 0
    st.session_state.demo_data = demo_data

# Access the loaded data from session state
demo_data = st.session_state.demo_data

# Sidebar: Frame selection and predicate modification
st.sidebar.subheader("Frame Controls")

# Sorted list of annotation keys (key timesteps)
key_timesteps = sorted([int(k) for k in demo_data.annotation_groundtruth.keys()])

# Initialize the frame to a default or session value
if "current_frame" not in st.session_state:
    st.session_state.current_frame = 0

# Handle "Previous" and "Next" buttons
col1, col2 = st.sidebar.columns(2)

if col1.button("Previous Key Timestep"):
    new_frame = get_previous_keyframe(st.session_state.current_frame, key_timesteps)
    st.session_state.current_frame = new_frame
    st.session_state.frame_slider = new_frame

if col2.button("Next Key Timestep"):
    new_frame = get_next_keyframe(st.session_state.current_frame, key_timesteps)
    st.session_state.current_frame = new_frame
    st.session_state.frame_slider = new_frame


def _on_slider_change():
    st.session_state.current_frame = st.session_state.frame_slider


# Update the slider with the current frame
frame = st.sidebar.slider(
    "Select Frame",
    min_value=0,
    max_value=demo_data.max_timesteps - 1,
    value=st.session_state.current_frame,
    key="frame_slider",
    on_change=_on_slider_change,
)

# Sidebar: Automatically refresh forms when any form is submitted
if "refresh_sidebar" not in st.session_state:
    st.session_state.refresh_sidebar = False

# Form: Manual Demo Annotation
with st.sidebar.form(key="add_new_predicates"):
    st.subheader("Manual Demo Annotation")
    add_predicates = st.multiselect("Select predicates to add", config.predicate_list)
    submitted_add = st.form_submit_button("Add selected predicates")

    if submitted_add:
        if str(frame) not in demo_data.annotation_groundtruth:
            demo_data.annotation_groundtruth[str(frame)] = []
        for pred in add_predicates:
            if pred not in demo_data.annotation_groundtruth[str(frame)]:
                demo_data.annotation_groundtruth[str(frame)].append(pred)

        clean_empty_keys(demo_data.annotation_groundtruth)

        st.session_state.refresh_main_view = True
        st.session_state.refresh_sidebar = True
        st.success(f"Added selected predicates to frame {frame}")
        st.write(f"Updated predicates: {demo_data.annotation_groundtruth.get(str(frame), [])}")

# Form: Automated Demo Annotation
if args.enable_automation and openai_client is not None:
    with st.sidebar.form(key="auto_annotation"):
        st.subheader("Automated Demo Annotation")

        box_camera_choices = copy.copy(demo_data.camera_choices)
        box_camera_choices.insert(0, "all_cameras")
        selected_camera = st.selectbox("Choose a camera", box_camera_choices)
        incontext_save = st.form_submit_button("Use current demo as in-context example")
        st.write("Automated Annotation Parameters")
        skip_value = st.number_input("Frame Skip", min_value=1, max_value=100, value=10, step=1)
        extraction_type = st.radio(
            "Generate Annotations For",
            options=["key_frames", "all_frames"],
            index=0,
        )
        vlm_annotations = st.form_submit_button("Generate VLM annotations for current demo")

        incontext_path = os.path.join(config.incontext_examples_path, "incontext_example")
        if incontext_save:
            save_incontext_annotations(demo_data, incontext_path, selected_camera, config.predicate_list)
            st.success(f"Saved annotations of {selected_demo} || {selected_camera} as in-context examples")

        if vlm_annotations:
            demo_data.annotation_groundtruth = generate_vlm_annotations(
                demo_data,
                openai_client,
                config.llm_model,
                use_structured_output,
                skip_value,
                selected_camera,
                SYSTEM_PROMPT,
                INCONTEXT_PROMPT,
                KEYFRAME_SUBPROMPT,
                ALLFRAME_SUBPROMPT,
                config.demo_path,
                config.incontext_examples_path,
                extraction_type=extraction_type,
            )

# Form: Modify existing Annotations
if str(frame) in demo_data.annotation_groundtruth:
    with st.sidebar.form(key="modify_annotations"):
        st.subheader("Modify Annotations")
        existing_predicates = demo_data.annotation_groundtruth.get(str(frame), [])

        if existing_predicates:
            remove_predicates = st.multiselect("Select predicates to remove", existing_predicates)
            submitted_modify = st.form_submit_button("Remove selected predicates")

            if submitted_modify:
                for pred in remove_predicates:
                    demo_data.annotation_groundtruth[str(frame)].remove(pred)

                clean_empty_keys(demo_data.annotation_groundtruth)

                st.session_state.refresh_main_view = True
                st.session_state.refresh_sidebar = True
                st.write(f"Updated predicates: {demo_data.annotation_groundtruth.get(str(frame), [])}")
        else:
            st.info("No predicates to modify for this frame.")
else:
    st.sidebar.info("No annotations exist for this frame.")

# Form: Save annotations
with st.sidebar.form(key="save_annotations"):
    st.subheader("Save Demo Annotations")
    submitted_save_sparse = st.form_submit_button("Save Labeled Annotations")
    submitted_save_dense = st.form_submit_button("Save Dense Timestep Annotations")
    if submitted_save_sparse:
        save_annotations(demo_data)

    if submitted_save_dense:
        save_annotations(demo_data, config.predicate_index_map, dense=True)

# Reset sidebar if needed
if st.session_state.refresh_sidebar:
    st.session_state.refresh_sidebar = False

# Main content area: Show the frame
if "refresh_main_view" in st.session_state and st.session_state.refresh_main_view:
    show_frame(demo_data, frame, config.predicate_list, selected_demo)
    st.session_state.refresh_main_view = False
else:
    show_frame(demo_data, frame, config.predicate_list, selected_demo)

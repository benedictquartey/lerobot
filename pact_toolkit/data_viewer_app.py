# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

"""
High-Level Description:
Streamlit application for visualizing and interacting with demonstration data.
Allows users to select demos, view frames, and extract data segments based on predicates or skills.
"""

import argparse
import copy

import streamlit as st
import yaml
from utils.demodata_classes import DemoData, load_config
from utils.segment_utils import get_data_segment, load_annotated_data
from utils.viewer_app_utils import update_frame, visualize_demo_data

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Run Streamlit data viewer app with a config file.")
parser.add_argument("--main_config", required=True, help="Path to the main config file")
parser.add_argument("--skill_config", required=True, help="Path to the skill config file")
args, unknown = parser.parse_known_args()

# Load configuration
config = load_config(args.main_config)

# Load skill information
with open(args.skill_config) as f:
    skillconfig = yaml.safe_load(f)
    skill_set = {}
    for skillname in skillconfig["demo_subskills"]:
        skill_set[skillname] = skillconfig["demo_subskills"][skillname]["goal_state_in_demo"]

# UI configurations
st.set_page_config(page_title="Skill Studio Data Viewer", page_icon=":bridge_at_night:", layout="wide")

# Sidebar: Choose which demo to load
st.sidebar.subheader("Select Demo")
selected_demo = st.sidebar.selectbox("Choose a demo to load", config.demo_folders)
reload_button = st.sidebar.button("Reload Demo Data")

# Sidebar: Choose label type
st.sidebar.subheader("Label Type")
label_type = st.sidebar.selectbox("Select label type", ["predicates", "skills"])

# Load data or reload based on button click
if reload_button or "loaded_demo" not in st.session_state or st.session_state.loaded_demo != selected_demo:
    demo_name = selected_demo
    episode_index = config.get_episode_index(selected_demo)
    
    # Load annotated data from LeRobot dataset
    demo_data_list, total_predicate_symbol_map, total_skill_symbol_map = load_annotated_data(
        dataset_path=config.dataset_path,
        episode_indices=[episode_index],
        predicate_map=config.predicate_index_map,
        skill_set=skill_set,
        label_type=label_type,
    )
    
    demo_data = demo_data_list[0]
    predicate_symbol_map = total_predicate_symbol_map[0]
    skill_symbol_map = total_skill_symbol_map[0]

    st.session_state.loaded_demo = selected_demo
    st.session_state.current_frame = 0
    st.session_state.demo_data = demo_data
    st.session_state.predicate_symbol_map = predicate_symbol_map
    st.session_state.skill_symbol_map = skill_symbol_map

    # Store a deep copy of the original data
    st.session_state.original_demo_data = copy.deepcopy(demo_data)
    st.session_state.original_predicate_symbol_map = copy.deepcopy(predicate_symbol_map)
    st.session_state.original_skill_symbol_map = copy.deepcopy(skill_symbol_map)
    st.session_state.refresh_main_view = True

# Access the loaded data from session state
demo_data = st.session_state.demo_data
predicate_symbol_map = st.session_state.predicate_symbol_map
skill_symbol_map = st.session_state.skill_symbol_map

# Determine the number of timesteps
max_timesteps = demo_data.robot_state.observation_state.shape[0]

# Sidebar: Frame selection and predicate modification
st.sidebar.subheader("Frame Controls")

if "current_frame" not in st.session_state:
    st.session_state.current_frame = 0

col1, col2 = st.sidebar.columns(2)

if col1.button("Previous Frame"):
    st.session_state.current_frame = max(0, st.session_state.current_frame - 1)

if col2.button("Next Frame"):
    st.session_state.current_frame = min(max_timesteps - 1, st.session_state.current_frame + 1)

frame = st.sidebar.slider(
    "Select Frame",
    min_value=0,
    max_value=max_timesteps - 1,
    value=st.session_state.current_frame,
    key="frame_slider",
    on_change=update_frame,
)

# Form: Get Data Segment
with st.sidebar.form(key="get_data_segment"):
    st.subheader("View Data Segments")
    if label_type == "predicates":
        add_labels = st.multiselect("Select desired predicates", config.predicate_list)
    elif label_type == "skills":
        add_labels = st.selectbox("Select desired skills", list(skill_set.keys()))
    exact_match = st.checkbox("Exact Match", value=False)
    submitted_add = st.form_submit_button("Get segments")

    if submitted_add:
        # Use the original data when getting segments
        original_demo_data: DemoData = st.session_state.original_demo_data

        # Get data segment
        segment_demo_data = get_data_segment(
            segment_labels=add_labels,
            demo_data=original_demo_data,
            predicate_map=config.predicate_index_map,
            skill_set=skill_set,
            exact_match=exact_match,
            label_type=label_type,
        )

        if segment_demo_data.robot_state.observation_state.size == 0:
            st.error(f"Could not find data segment for labels: {add_labels}")
        else:
            st.success(f"Obtained data segment for labels: {add_labels}")
            st.session_state.demo_data = segment_demo_data
            st.session_state.refresh_main_view = True

# Main content area: Show the frame after any updates
if "refresh_main_view" in st.session_state and st.session_state.refresh_main_view:
    visualize_demo_data(
        demo_data=st.session_state.demo_data,
        predicate_symbol_map=st.session_state.predicate_symbol_map,
        skill_symbol_map=st.session_state.skill_symbol_map,
        frame=st.session_state.current_frame,
        label_type=label_type,
        predicate_map=config.predicate_index_map,
    )
    st.session_state.refresh_main_view = False
else:
    visualize_demo_data(
        demo_data=st.session_state.demo_data,
        predicate_symbol_map=st.session_state.predicate_symbol_map,
        skill_symbol_map=st.session_state.skill_symbol_map,
        frame=st.session_state.current_frame,
        label_type=label_type,
        predicate_map=config.predicate_index_map,
    )

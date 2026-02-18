# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.
"""
High-Level Description:
Contains data classes for storing and processing data from task demonstrations.
Supports LeRobot dataset format (parquet + video).
"""

from __future__ import annotations

import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import yaml
from PIL import Image
from pydantic import BaseModel


@dataclass
class PredicateClassification(BaseModel):
    """
    Data class to store predicate classification information from LLM.
    """

    frame_idx: int
    true_predicates: List[str]
    false_predicates: List[str]


@dataclass
class PredicateClassificationList(BaseModel):
    """
    Data class to store a list of predicate classification objects.
    """

    result: List[PredicateClassification]


@dataclass
class RobotStateData:
    """
    Data class to store robot state information.
    
    For LeRobot datasets:
    - observation_state: sensor readings (observation.state in parquet)
    - action: commanded values (action in parquet)
    - timestamps: frame timestamps (timestamp in parquet)
    """

    observation_state: np.ndarray  # observation.state from LeRobot
    action: np.ndarray             # action from LeRobot
    timestamps: np.ndarray         # timestamp from LeRobot


@dataclass
class WorldStateData:
    """
    Data class to store world state information.
    """

    world_state_timestamps: np.ndarray
    extrinsics_data: Dict[str, np.ndarray]
    intrinsics_data: Dict[str, np.ndarray]
    rgb_data: Dict[str, np.ndarray]
    depth_data: Dict[str, np.ndarray]
    keypoint_idxs: np.ndarray | None = None
    workspace_args: np.ndarray | None = None


@dataclass
class LabelData:
    """
    Data class to store labels for predicates and skills.
    """

    predicate_labels: np.ndarray
    skill_labels: np.ndarray


class DatasetConfig:
    """
    Configuration for LeRobot datasets.
    
    Loads dataset metadata, camera information, and predicate definitions
    from a YAML config file and the LeRobot dataset structure.
    """

    def __init__(self, config_file_path: str):
        """
        Initialize dataset configuration.
        
        Args:
            config_file_path: Path to YAML config file
        """
        with open(config_file_path, "r") as config_file:
            config = yaml.safe_load(config_file)
        
        # Dataset path
        self.dataset_path = os.path.expandvars(config["dataset_path"])
        self.demo_path = self.dataset_path  # Alias for compatibility
        
        # Load LeRobot info to get cameras and episode count
        from utils.lerobot_adapter import load_lerobot_info, get_camera_keys, list_episodes
        from pathlib import Path
        
        info = load_lerobot_info(Path(self.dataset_path))
        
        # Episodes become "demo folders"
        episodes = list_episodes(self.dataset_path)
        self.demo_folders = [f"episode_{i}" for i in episodes]
        self.episodes = episodes
        
        # Cameras from config or auto-detect from dataset
        if "cameras" in config:
            self.workspace_cameras = config["cameras"]
        else:
            self.workspace_cameras = get_camera_keys(info)
        
        # Dataset metadata
        self.fps = info.get("fps", 30)
        self.robot_type = info.get("robot_type", "unknown")
        
        # Predicate configuration (multiple sources, in priority order)
        self.pddl_domain_file = config.get("pddl_domain")
        self.pddl_problem_file = config.get("pddl_problem")
        
        if self.pddl_domain_file and self.pddl_problem_file:
            # Option 1: From PDDL files
            from utils.pddl_utils import get_predicate_names_from_domain_and_problem
            self.pddl_domain_file = os.path.expandvars(self.pddl_domain_file)
            self.pddl_problem_file = os.path.expandvars(self.pddl_problem_file)
            self.predicate_list = get_predicate_names_from_domain_and_problem(
                self.pddl_domain_file, self.pddl_problem_file
            )
        elif "predicates" in config:
            # Option 2: Defined directly in config
            self.predicate_list = config["predicates"]
        else:
            # Option 3: Try to load from annotations config in dataset
            from utils.lerobot_adapter import load_annotation_config
            ann_config = load_annotation_config(Path(self.dataset_path))
            self.predicate_list = ann_config.get("predicates", [])
        
        self.predicate_index_map = {predicate: idx for idx, predicate in enumerate(self.predicate_list)}
        
        # VLM settings (optional)
        self.llm_model = config.get("llm_model")
        self.prompts_path = config.get("prompts_path")
        self.incontext_examples_path = config.get("incontext_examples_path")
    
    def get_episode_index(self, demo_name: str) -> int:
        """Convert demo name (e.g., 'episode_0') to episode index."""
        return int(demo_name.replace("episode_", ""))


def load_config(config_file_path: str) -> DatasetConfig:
    """
    Load dataset configuration from a YAML file.
    
    Args:
        config_file_path: Path to YAML config file
        
    Returns:
        DatasetConfig instance
    """
    return DatasetConfig(config_file_path)


class DemoData:
    """
    Encapsulates data loaded from a demonstration episode.
    
    Use DemoData.from_lerobot() to load from a LeRobot dataset,
    or initialize with empty path for segment composition operations.
    """

    @classmethod
    def from_lerobot(
        cls,
        dataset_path: str,
        episode_index: int,
        cameras: List[str] | None = None,
    ) -> "DemoData":
        """
        Load a single episode from a LeRobot dataset.
        
        Args:
            dataset_path: Path to LeRobot dataset root
            episode_index: Episode number to load
            cameras: Camera keys to load (auto-detect if None)
            
        Returns:
            DemoData instance with episode data
            
        Example:
            demo = DemoData.from_lerobot("lerobot_datasets/pick_cube", episode_index=0)
        """
        from utils.lerobot_adapter import load_lerobot_episode
        return load_lerobot_episode(dataset_path, episode_index, cameras)

    def __init__(self, workspace_cameras: List[str] | None = None):
        """
        Initialize an empty DemoData object for segment composition.
        
        For loading data from a dataset, use DemoData.from_lerobot() instead.
        
        Args:
            workspace_cameras: List of camera names (for empty initialization)
        """
        workspace_cameras = workspace_cameras if workspace_cameras is not None else []
        
        self.demo_path = ""
        self.demo_name = ""
        self.metadata = {}
        self.annotation_groundtruth = {}
        self.camera_choices = workspace_cameras
        self._is_lerobot = True
        self._episode_index = None

        self.robot_state = RobotStateData(
            observation_state=np.array([]),
            action=np.array([]),
            timestamps=np.array([]),
        )
        self.world_state = WorldStateData(
            world_state_timestamps=np.array([]),
            extrinsics_data={camera: np.array([]) for camera in self.camera_choices},
            intrinsics_data={camera: np.array([]) for camera in self.camera_choices},
            rgb_data={camera: np.array([]) for camera in self.camera_choices},
            depth_data={camera: None for camera in self.camera_choices},
            keypoint_idxs=None,
            workspace_args=None,
        )
        self.labels = LabelData(predicate_labels=np.array([]), skill_labels=np.array([]))
        self.max_timesteps = 0

    def is_lerobot(self) -> bool:
        """Check if this DemoData was loaded from LeRobot format."""
        return getattr(self, "_is_lerobot", True)

    def get_episode_index(self) -> int | None:
        """Get the episode index if available."""
        return getattr(self, "_episode_index", None)

    def save_annotation(self) -> None:
        """
        Save the current annotation_groundtruth to the dataset.
        
        Saves to meta/annotations/sparse/episode_N.json
        """
        from pathlib import Path
        from utils.lerobot_adapter import save_sparse_annotation
        
        if self._episode_index is not None:
            save_sparse_annotation(
                Path(self.demo_path),
                self._episode_index,
                self.annotation_groundtruth,
            )
        else:
            # Fallback: save to demo_annotation.json in demo_path
            if self.demo_path:
                annotation_path = os.path.join(self.demo_path, "demo_annotation.json")
                with open(annotation_path, "w") as f:
                    json.dump(self.annotation_groundtruth, f, indent=2)

    @staticmethod
    def process_image(binary_item: bytes, type: str) -> np.ndarray:
        """
        Processes a single binary item by converting it to an image array.

        Args:
            binary_item: A single binary item representing image data.
            type: The camera type (for logging).

        Returns:
            The processed image as a NumPy array.
        """
        img = Image.open(io.BytesIO(binary_item))
        return np.array(img)

    @staticmethod
    def convert_binary_to_images(binary_data: np.ndarray, type: str) -> np.ndarray:
        """
        Converts an array of binary image data into a NumPy array of images.

        Args:
            binary_data: A NumPy array containing binary image data for each image.
            type: The camera type (for logging).

        Returns:
            A NumPy array of processed images.
        """
        print(f"\tConverting {type} binary data to images...")

        with ThreadPoolExecutor() as executor:
            images = list(executor.map(lambda item: DemoData.process_image(item, type), binary_data))

        return np.array(images)

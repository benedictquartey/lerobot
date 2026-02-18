# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

"""
LeRobot Dataset Adapter

Provides utilities for loading and exporting LeRobot datasets,
enabling seamless integration with the existing DemoData-based pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from utils.demodata_classes import DemoData


# =============================================================================
# LOADING FUNCTIONS
# =============================================================================


def load_lerobot_info(dataset_path: Path) -> dict:
    """
    Load info.json from a LeRobot dataset.
    
    Args:
        dataset_path: Path to dataset root
        
    Returns:
        Parsed info.json contents
    """
    info_path = dataset_path / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"info.json not found at {info_path}")
    
    with open(info_path) as f:
        return json.load(f)


def get_camera_keys(info: dict) -> List[str]:
    """
    Extract camera keys from info.json features.
    
    Camera features have dtype="video".
    
    Args:
        info: Parsed info.json
        
    Returns:
        List of camera feature keys (e.g., ["observation.images.hand_eye"])
    """
    cameras = []
    for key, spec in info.get("features", {}).items():
        if spec.get("dtype") == "video":
            cameras.append(key)
    return cameras


def get_state_action_keys(info: dict) -> Tuple[str, str]:
    """
    Get the observation state and action keys from info.json.
    
    Args:
        info: Parsed info.json
        
    Returns:
        Tuple of (state_key, action_key)
    """
    state_key = "observation.state"
    action_key = "action"
    
    # Verify they exist
    features = info.get("features", {})
    if state_key not in features:
        # Try to find alternative
        for key in features:
            if "state" in key.lower() and features[key].get("dtype") == "float32":
                state_key = key
                break
    
    return state_key, action_key


def load_episodes_metadata(dataset_path: Path) -> pd.DataFrame:
    """
    Load episode metadata from meta/episodes parquet.
    
    Args:
        dataset_path: Path to dataset root
        
    Returns:
        DataFrame with episode info (episode_index, length, etc.)
    """
    episodes_dir = dataset_path / "meta" / "episodes"
    if not episodes_dir.exists():
        raise FileNotFoundError(f"Episodes directory not found at {episodes_dir}")
    
    # Read all parquet files in episodes directory
    parquet_files = list(episodes_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {episodes_dir}")
    
    dfs = [pd.read_parquet(f) for f in parquet_files]
    return pd.concat(dfs, ignore_index=True).sort_values("episode_index")


def load_episode_data(dataset_path: Path, episode_index: int) -> pd.DataFrame:
    """
    Load data for a specific episode from the data parquet files.
    
    Args:
        dataset_path: Path to dataset root
        episode_index: Which episode to load
        
    Returns:
        DataFrame with episode data filtered by episode_index
    """
    data_dir = dataset_path / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found at {data_dir}")
    
    # Read all parquet files
    parquet_files = list(data_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")
    
    dfs = [pd.read_parquet(f) for f in parquet_files]
    full_df = pd.concat(dfs, ignore_index=True)
    
    # Filter to requested episode
    episode_df = full_df[full_df["episode_index"] == episode_index].copy()
    episode_df = episode_df.sort_values("frame_index").reset_index(drop=True)
    
    if len(episode_df) == 0:
        raise ValueError(f"Episode {episode_index} not found in dataset")
    
    return episode_df


def list_episodes(dataset_path: str | Path) -> List[int]:
    """
    List all episode indices in a dataset.
    
    Args:
        dataset_path: Path to dataset root
        
    Returns:
        Sorted list of episode indices
    """
    path = Path(dataset_path)
    episodes_df = load_episodes_metadata(path)
    return sorted(episodes_df["episode_index"].unique().tolist())


def find_video_path(
    dataset_path: Path,
    camera_key: str,
    info: dict,
) -> Path:
    """
    Find the video file for a camera.
    
    Args:
        dataset_path: Path to dataset root
        camera_key: Camera feature key (e.g., "observation.images.hand_eye")
        info: Parsed info.json
        
    Returns:
        Path to the video file
    """
    # Get video path template from info.json
    video_path_template = info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    
    # For now, assume chunk-000/file-000 (single chunk datasets)
    # More complex chunking would need to look at episodes metadata
    video_path = video_path_template.format(
        video_key=camera_key,
        chunk_index=0,
        file_index=0,
    )
    
    full_path = dataset_path / video_path
    if not full_path.exists():
        raise FileNotFoundError(f"Video not found at {full_path}")
    
    return full_path


def decode_video_frames_for_episode(
    video_path: Path,
    episode_start_frame: int,
    episode_length: int,
    fps: int,
) -> np.ndarray:
    """
    Decode frames for a specific episode from a concatenated video.
    
    Args:
        video_path: Path to video file
        episode_start_frame: Global frame index where episode starts
        episode_length: Number of frames in episode
        fps: Video FPS
        
    Returns:
        np.ndarray of shape (T, H, W, 3) uint8
    """
    try:
        import av
    except ImportError:
        raise ImportError("pyav is required for video decoding. Install with: pip install av")
    
    frames = []
    container = av.open(str(video_path))
    
    # Get video stream
    stream = container.streams.video[0]
    
    # Seek to approximate position (timestamp-based)
    start_time = episode_start_frame / fps
    # Convert to stream time base
    start_pts = int(start_time / stream.time_base)
    
    container.seek(start_pts, stream=stream)
    
    # Decode frames
    frame_count = 0
    for frame in container.decode(video=0):
        # Skip frames until we reach the start
        current_frame_idx = int(frame.time * fps)
        if current_frame_idx < episode_start_frame:
            continue
        
        img = frame.to_ndarray(format="rgb24")
        frames.append(img)
        frame_count += 1
        
        if frame_count >= episode_length:
            break
    
    container.close()
    
    if len(frames) < episode_length:
        print(f"Warning: Only decoded {len(frames)} frames, expected {episode_length}")
    
    return np.array(frames) if frames else np.array([])


def decode_all_video_frames(video_path: Path) -> np.ndarray:
    """
    Decode ALL frames from a video file.
    
    Args:
        video_path: Path to video file
        
    Returns:
        np.ndarray of shape (T, H, W, 3) uint8
    """
    try:
        import av
    except ImportError:
        raise ImportError("pyav is required for video decoding. Install with: pip install av")
    
    frames = []
    container = av.open(str(video_path))
    
    for frame in container.decode(video=0):
        img = frame.to_ndarray(format="rgb24")
        frames.append(img)
    
    container.close()
    return np.array(frames) if frames else np.array([])


class LazyVideoFrames:
    """
    Lazy-loading video frames that decode on demand.
    
    Only decodes frames when accessed via __getitem__.
    Caches decoded frames to avoid re-decoding.
    """
    
    def __init__(
        self,
        video_path: Path,
        start_frame: int,
        num_frames: int,
        fps: int,
    ):
        self.video_path = video_path
        self.start_frame = start_frame
        self.num_frames = num_frames
        self.fps = fps
        self._cache: Dict[int, np.ndarray] = {}
        self._container = None
        self._shape = None
    
    def __len__(self) -> int:
        return self.num_frames
    
    def _get_shape(self) -> Tuple[int, int, int]:
        """Get frame shape by peeking at first frame."""
        if self._shape is None:
            import av
            container = av.open(str(self.video_path))
            stream = container.streams.video[0]
            self._shape = (stream.height, stream.width, 3)
            container.close()
        return self._shape
    
    @property
    def shape(self) -> Tuple[int, int, int, int]:
        """Return (T, H, W, C) shape."""
        h, w, c = self._get_shape()
        return (self.num_frames, h, w, c)
    
    def __getitem__(self, idx: Union[int, slice, np.ndarray, list]) -> np.ndarray:
        """Get frame(s) by index, decoding on demand."""
        if isinstance(idx, slice):
            # Handle slice
            start, stop, step = idx.indices(self.num_frames)
            frames = [self._get_frame(i) for i in range(start, stop, step or 1)]
            return np.array(frames)
        
        if isinstance(idx, (np.ndarray, list)):
            # Handle numpy array or list of indices
            indices = np.asarray(idx)
            frames = [self._get_frame(int(i)) for i in indices]
            return np.array(frames)
        
        # Handle negative index
        if idx < 0:
            idx = self.num_frames + idx
        
        if idx < 0 or idx >= self.num_frames:
            raise IndexError(f"Frame index {idx} out of range [0, {self.num_frames})")
        
        return self._get_frame(idx)
    
    def _get_frame(self, local_idx: int) -> np.ndarray:
        """Get a single frame, using cache if available."""
        if local_idx in self._cache:
            return self._cache[local_idx]
        
        # Decode the frame
        global_idx = self.start_frame + local_idx
        frame = self._decode_single_frame(global_idx)
        
        # Cache it (limit cache size to avoid memory issues)
        if len(self._cache) < 100:
            self._cache[local_idx] = frame
        
        return frame
    
    def _decode_single_frame(self, global_frame_idx: int) -> np.ndarray:
        """Decode a single frame from the video."""
        import av
        
        container = av.open(str(self.video_path))
        stream = container.streams.video[0]
        
        # Seek to approximate position
        target_time = global_frame_idx / self.fps
        target_pts = int(target_time / stream.time_base)
        
        container.seek(max(0, target_pts - 1000), stream=stream)
        
        # Find the exact frame
        for frame in container.decode(video=0):
            current_idx = int(frame.time * self.fps)
            if current_idx >= global_frame_idx:
                img = frame.to_ndarray(format="rgb24")
                container.close()
                return img
        
        container.close()
        # Return black frame if not found
        h, w, c = self._get_shape()
        return np.zeros((h, w, c), dtype=np.uint8)
    
    def to_numpy(self) -> np.ndarray:
        """Decode all frames to numpy array (for when you need all frames)."""
        return np.array([self._get_frame(i) for i in range(self.num_frames)])


def load_lerobot_episode(
    dataset_path: str | Path,
    episode_index: int,
    cameras: List[str] | None = None,
) -> "DemoData":
    """
    Load a single episode from a LeRobot dataset into DemoData format.
    
    Args:
        dataset_path: Path to dataset root
        episode_index: Which episode to load
        cameras: Camera keys to load (auto-detect if None)
        
    Returns:
        Populated DemoData instance
    """
    from utils.demodata_classes import DemoData, RobotStateData, WorldStateData
    
    path = Path(dataset_path)
    
    # Load metadata
    info = load_lerobot_info(path)
    episodes_meta = load_episodes_metadata(path)
    fps = info.get("fps", 30)
    
    # Get episode info
    episode_info = episodes_meta[episodes_meta["episode_index"] == episode_index]
    if len(episode_info) == 0:
        raise ValueError(f"Episode {episode_index} not found")
    episode_info = episode_info.iloc[0]
    
    episode_length = int(episode_info["length"])
    dataset_from_idx = int(episode_info.get("dataset_from_index", 0))
    
    # Auto-detect cameras if not specified
    if cameras is None:
        cameras = get_camera_keys(info)
    
    # Load episode data from parquet
    episode_df = load_episode_data(path, episode_index)
    num_frames = len(episode_df)
    
    # Get state and action keys
    state_key, action_key = get_state_action_keys(info)
    
    # Extract robot state arrays
    observation_state = np.stack(episode_df[state_key].values).astype(np.float32)
    action = np.stack(episode_df[action_key].values).astype(np.float32)
    timestamps = episode_df["timestamp"].values.astype(np.float32)
    
    # Create RobotStateData
    robot_state = RobotStateData(
        observation_state=observation_state,
        action=action,
        timestamps=timestamps,
    )
    
    # Create lazy video loaders for each camera (no decoding yet!)
    rgb_data = {}
    for cam in cameras:
        try:
            video_path = find_video_path(path, cam, info)
            
            # Get video timestamp range for this episode
            from_ts_key = f"videos/{cam}/from_timestamp"
            to_ts_key = f"videos/{cam}/to_timestamp"
            
            if from_ts_key in episode_info and to_ts_key in episode_info:
                # Use timestamp-based extraction
                from_ts = float(episode_info[from_ts_key])
                start_frame = int(from_ts * fps)
            else:
                # Fallback: use dataset_from_idx
                start_frame = dataset_from_idx
            
            # Create lazy loader - frames decoded on demand
            rgb_data[cam] = LazyVideoFrames(
                video_path=video_path,
                start_frame=start_frame,
                num_frames=num_frames,
                fps=fps,
            )
                
        except FileNotFoundError as e:
            print(f"Warning: Could not load camera {cam}: {e}")
            # Create placeholder (still as regular array for compatibility)
            rgb_data[cam] = np.zeros((num_frames, 480, 640, 3), dtype=np.uint8)
    
    # Create WorldStateData
    world_state = WorldStateData(
        world_state_timestamps=timestamps,
        rgb_data=rgb_data,
        depth_data={cam: None for cam in cameras},
        extrinsics_data={cam: np.eye(4) for cam in cameras},
        intrinsics_data={cam: np.eye(3) for cam in cameras},
        keypoint_idxs=None,
        workspace_args=None,
    )
    
    # Load annotations if they exist
    annotation_groundtruth = load_sparse_annotation(path, episode_index)
    
    # Extract motor names from info.json features
    # Handles both formats:
    #   - {'motors': ['name1', 'name2']} (aloha style)
    #   - ['name1', 'name2'] (pick_cube style)
    state_names = None
    features = info.get("features", {})
    if state_key in features:
        names = features[state_key].get("names")
        if isinstance(names, dict) and "motors" in names:
            state_names = names["motors"]
        elif isinstance(names, list):
            state_names = names
    
    # Create DemoData instance
    demo = DemoData.__new__(DemoData)
    demo.demo_path = str(path)
    demo.demo_name = f"episode_{episode_index}"
    demo.camera_choices = cameras
    demo.max_timesteps = num_frames
    demo.metadata = {
        "lerobot_info": info,
        "episode_index": episode_index,
        "fps": fps,
        "robot_type": info.get("robot_type", "unknown"),
        "state_names": state_names,  # Motor names for detailed display
        "state_dim": observation_state.shape[1] if len(observation_state.shape) > 1 else 1,
        "action_dim": action.shape[1] if len(action.shape) > 1 else 1,
    }
    demo.annotation_groundtruth = annotation_groundtruth
    demo.robot_state = robot_state
    demo.world_state = world_state
    demo.labels = None  # Populated by segment_utils when needed
    
    # Mark as LeRobot format
    demo._is_lerobot = True
    demo._episode_index = episode_index
    
    return demo


# =============================================================================
# ANNOTATION FUNCTIONS
# =============================================================================


def get_annotations_dir(dataset_path: Path) -> Path:
    """Get the annotations directory path."""
    return dataset_path / "meta" / "annotations"


def load_sparse_annotation(
    dataset_path: Path,
    episode_index: int,
) -> Dict[str, List[str]]:
    """
    Load sparse keyframe annotations for an episode.
    
    Args:
        dataset_path: Path to dataset root
        episode_index: Episode number
        
    Returns:
        Dict mapping frame_str -> list of predicates
    """
    ann_path = get_annotations_dir(dataset_path) / "sparse" / f"episode_{episode_index}.json"
    
    if ann_path.exists():
        with open(ann_path) as f:
            return json.load(f)
    
    return {}


def save_sparse_annotation(
    dataset_path: Path,
    episode_index: int,
    annotations: Dict[str, List[str]],
) -> None:
    """
    Save sparse keyframe annotations for an episode.
    
    Args:
        dataset_path: Path to dataset root
        episode_index: Episode number
        annotations: Dict mapping frame_str -> list of predicates
    """
    ann_dir = get_annotations_dir(dataset_path) / "sparse"
    ann_dir.mkdir(parents=True, exist_ok=True)
    
    ann_path = ann_dir / f"episode_{episode_index}.json"
    with open(ann_path, "w") as f:
        json.dump(annotations, f, indent=2)


def load_dense_labels(
    dataset_path: Path,
    episode_index: int,
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """
    Load dense per-frame labels for an episode.
    
    Args:
        dataset_path: Path to dataset root
        episode_index: Episode number
        
    Returns:
        Tuple of (predicate_labels, skill_labels)
    """
    ann_path = get_annotations_dir(dataset_path) / "dense" / f"episode_{episode_index}.json"
    
    if ann_path.exists():
        with open(ann_path) as f:
            data = json.load(f)
        return data.get("predicate_labels", {}), data.get("skill_labels", {})
    
    return {}, {}


def save_dense_labels(
    dataset_path: Path,
    episode_index: int,
    predicate_labels: Dict[str, List[str]],
    skill_labels: Dict[str, str],
    predicate_labels_vector: Dict[str, List[float]] | None = None,
    task_progress: Dict[str, float] | None = None,
    predicate_index_map: Dict[str, int] | None = None,
) -> None:
    """
    Save dense per-frame labels for an episode.
    
    Args:
        dataset_path: Path to dataset root
        episode_index: Episode number
        predicate_labels: Dict mapping frame_str -> list of predicates (human-readable)
        skill_labels: Dict mapping frame_str -> skill name (human-readable)
        predicate_labels_vector: Dict mapping frame_str -> multi-hot predicate vector
        task_progress: Dict mapping frame_str -> progress value (0.0 to 1.0)
        predicate_index_map: Dict mapping predicate name -> index (for reproducibility)
        
    Note:
        skill_labels_vector is NOT saved - skills are one-hot, so the string name
        + label_config.json's skill_index_map is sufficient to reconstruct vectors.
        predicate_labels_vector IS saved since predicates are multi-hot (multiple true).
    """
    ann_dir = get_annotations_dir(dataset_path) / "dense"
    ann_dir.mkdir(parents=True, exist_ok=True)
    
    data = {
        "predicate_labels": predicate_labels,
        "skill_labels": skill_labels,
    }
    
    # Add predicate vector if provided (useful for multi-hot predicates)
    if predicate_labels_vector is not None:
        data["predicate_labels_vector"] = predicate_labels_vector
    
    # Add task progress if provided (0.0 to 1.0 linear progress)
    if task_progress is not None:
        data["task_progress"] = task_progress
    
    ann_path = ann_dir / f"episode_{episode_index}.json"
    with open(ann_path, "w") as f:
        json.dump(data, f, indent=2)
    
    # Save predicate index map as a separate config file (once per dataset, not per episode)
    if predicate_index_map is not None:
        config_path = ann_dir / "label_config.json"
        config_data = {}
        if config_path.exists():
            with open(config_path) as f:
                config_data = json.load(f)
        
        config_data["predicate_index_map"] = predicate_index_map
        
        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2)


def load_annotation_config(dataset_path: Path) -> dict:
    """Load annotation configuration (predicate definitions, etc.)."""
    config_path = get_annotations_dir(dataset_path) / "config.json"
    
    if config_path.exists():
        with open(config_path) as f:
            return json.load(f)
    
    return {}


def save_annotation_config(
    dataset_path: Path,
    config: dict,
) -> None:
    """Save annotation configuration."""
    ann_dir = get_annotations_dir(dataset_path)
    ann_dir.mkdir(parents=True, exist_ok=True)
    
    config_path = ann_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)


# =============================================================================
# EXPORT FUNCTIONS
# =============================================================================


def encode_video(
    frames: np.ndarray,
    output_path: Path,
    fps: int,
    codec: str = "libx264",
) -> None:
    """
    Encode frames to MP4 video.
    
    Args:
        frames: np.ndarray of shape (T, H, W, 3) uint8
        output_path: Path to output video file
        fps: Frames per second
        codec: Video codec (default: libx264 for compatibility, av1 for LeRobot standard)
    """
    try:
        import av
    except ImportError:
        raise ImportError("pyav is required for video encoding. Install with: pip install av")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    container = av.open(str(output_path), mode="w")
    stream = container.add_stream(codec, rate=fps)
    stream.width = frames.shape[2]
    stream.height = frames.shape[1]
    stream.pix_fmt = "yuv420p"
    
    for frame_data in frames:
        frame = av.VideoFrame.from_ndarray(frame_data, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    
    # Flush encoder
    for packet in stream.encode():
        container.mux(packet)
    
    container.close()


class LeRobotDatasetWriter:
    """
    Accumulates multiple episodes and writes them as a single LeRobot dataset.
    
    Since LeRobot concatenates all episodes into single parquet/video files,
    this writer accumulates data and writes everything on finalize().
    
    Usage:
        writer = LeRobotDatasetWriter(output_path, fps=30)
        for demo in demos:
            writer.add_episode(demo_data, annotations={"0": ["pred1"]})
        writer.finalize()
    """
    
    def __init__(
        self,
        output_path: str | Path,
        fps: int = 30,
        video_codec: str = "libx264",
        task_description: str = "Robot manipulation task",
        robot_type: str = "unknown",
        state_names: List[str] | None = None,
        action_names: List[str] | None = None,
    ):
        """
        Initialize the writer.
        
        Args:
            output_path: Path to output dataset directory
            fps: Frames per second
            video_codec: Video codec (libx264 for compatibility, av1 for LeRobot standard)
            task_description: Description of the task
            robot_type: Robot type identifier
            state_names: List of motor/state names for observation.state
            action_names: List of motor/action names for action
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.video_codec = video_codec
        self.task_description = task_description
        self.robot_type = robot_type
        self.state_names = state_names
        self.action_names = action_names
        
        # Accumulators (video frames are streamed to disk, not stored in memory)
        self.all_data_records: List[dict] = []
        self.episode_metadata: List[dict] = []
        self.annotations: Dict[int, dict] = {}  # episode_idx -> annotations
        
        # Streaming video writers (opened lazily on first episode)
        self._video_writers: Dict[str, "av.container.OutputContainer"] = {}
        self._video_streams: Dict[str, "av.stream.Stream"] = {}
        self._video_frame_counts: Dict[str, int] = {}
        
        # Schema info (set on first episode)
        self.cameras: List[str] | None = None
        self.state_dim: int | None = None
        self.action_dim: int | None = None
        self.camera_dims: Dict[str, Tuple[int, int]] = {}  # cam -> (height, width)
        
        # Counters
        self.global_index = 0
        self.episode_count = 0
    
    def add_episode(
        self,
        demo_data: "DemoData",
        sparse_annotations: Dict[str, List[str]] | None = None,
        dense_annotations: Dict[str, dict] | None = None,
    ) -> None:
        """
        Add one episode (demo) to the dataset.
        
        Args:
            demo_data: DemoData instance containing the episode
            sparse_annotations: Optional sparse keyframe annotations
            dense_annotations: Optional dense per-frame annotations
        """
        num_frames = demo_data.max_timesteps
        
        import av as _av

        # Initialize schema and streaming video writers on first episode
        if self.cameras is None:
            self.cameras = demo_data.camera_choices
            self.state_dim = demo_data.robot_state.observation_state.shape[1]
            self.action_dim = demo_data.robot_state.action.shape[1]
            
            # Open streaming video writers for each camera
            for cam in self.cameras:
                cam_sample = demo_data.world_state.rgb_data[cam][0]
                h, w = cam_sample.shape[0], cam_sample.shape[1]
                self.camera_dims[cam] = (h, w)
                
                video_dir = self.output_path / "videos" / cam / "chunk-000"
                video_dir.mkdir(parents=True, exist_ok=True)
                video_path = video_dir / "file-000.mp4"
                
                container = _av.open(str(video_path), mode="w")
                stream = container.add_stream(self.video_codec, rate=self.fps)
                stream.height = h
                stream.width = w
                stream.pix_fmt = "yuv420p"
                
                self._video_writers[cam] = container
                self._video_streams[cam] = stream
                self._video_frame_counts[cam] = 0
        
        # Track episode boundaries
        episode_start_idx = self.global_index
        video_start_frame = self._video_frame_counts[self.cameras[0]]
        
        # Normalize timestamps to start from 0
        timestamps = demo_data.robot_state.timestamps.copy()
        if len(timestamps) > 0:
            timestamps = timestamps - timestamps[0]
        
        # Add data rows
        for i in range(num_frames):
            self.all_data_records.append({
                "observation.state": demo_data.robot_state.observation_state[i].tolist(),
                "action": demo_data.robot_state.action[i].tolist(),
                "timestamp": float(timestamps[i]),
                "frame_index": i,
                "episode_index": self.episode_count,
                "index": self.global_index,
                "task_index": 0,
            })
            self.global_index += 1
        
        # Stream video frames directly to disk
        for cam in self.cameras:
            cam_frames = demo_data.world_state.rgb_data[cam]
            stream = self._video_streams[cam]
            container = self._video_writers[cam]
            for frame_data in cam_frames:
                video_frame = _av.VideoFrame.from_ndarray(np.asarray(frame_data), format="rgb24")
                for packet in stream.encode(video_frame):
                    container.mux(packet)
                self._video_frame_counts[cam] += 1
        
        # Calculate video timestamps
        video_from_ts = video_start_frame / self.fps
        video_to_ts = (video_start_frame + num_frames) / self.fps
        
        # Track episode metadata
        self.episode_metadata.append({
            "episode_index": self.episode_count,
            "length": num_frames,
            "tasks": [self.task_description],
            "dataset_from_index": episode_start_idx,
            "dataset_to_index": self.global_index,
            "video_from_timestamp": video_from_ts,
            "video_to_timestamp": video_to_ts,
        })
        
        # Store annotations
        if sparse_annotations or dense_annotations:
            self.annotations[self.episode_count] = {
                "sparse": sparse_annotations or {},
                "dense": dense_annotations or {},
            }
        
        self.episode_count += 1
        print(f"  Added episode {self.episode_count - 1}: {num_frames} frames")
    
    def finalize(self) -> None:
        """Write all accumulated data to disk as a LeRobot dataset."""
        if self.episode_count == 0:
            print("Warning: No episodes to write")
            return
        
        print(f"\nWriting LeRobot dataset to {self.output_path}")
        print(f"  Episodes: {self.episode_count}")
        print(f"  Total frames: {self.global_index}")
        print(f"  Cameras: {self.cameras}")
        
        # 1. Write data parquet
        self._write_data_parquet()
        
        # 2. Finalize streaming video writers
        self._finalize_videos()
        
        # 3. Write meta/info.json
        self._write_info_json()
        
        # 4. Write meta/episodes parquet
        self._write_episodes_parquet()
        
        # 5. Write meta/stats.json
        self._write_stats_json()
        
        # 6. Write meta/tasks.parquet
        self._write_tasks_parquet()
        
        # 7. Write annotations
        self._write_annotations()
        
        # 8. Write README dataset card (enables HF Dataset Viewer)
        self._write_readme()
        
        print(f"✅ Dataset written to {self.output_path}")
    
    def _write_data_parquet(self) -> None:
        """Write all data to parquet with LeRobot-compatible schema."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        
        data_dir = self.output_path / "data" / "chunk-000"
        data_dir.mkdir(parents=True, exist_ok=True)
        
        n = len(self.all_data_records)
        
        state_arrays = np.array(
            [r["observation.state"] for r in self.all_data_records], dtype=np.float32
        )
        action_arrays = np.array(
            [r["action"] for r in self.all_data_records], dtype=np.float32
        )
        
        state_dim = state_arrays.shape[1]
        action_dim = action_arrays.shape[1]
        
        state_flat = pa.array(state_arrays.ravel(), type=pa.float32())
        action_flat = pa.array(action_arrays.ravel(), type=pa.float32())
        
        state_col = pa.FixedSizeListArray.from_arrays(state_flat, state_dim)
        action_col = pa.FixedSizeListArray.from_arrays(action_flat, action_dim)
        
        table = pa.table({
            "action": action_col,
            "observation.state": state_col,
            "timestamp": pa.array(
                [r["timestamp"] for r in self.all_data_records], type=pa.float32()
            ),
            "frame_index": pa.array(
                [r["frame_index"] for r in self.all_data_records], type=pa.int64()
            ),
            "episode_index": pa.array(
                [r["episode_index"] for r in self.all_data_records], type=pa.int64()
            ),
            "index": pa.array(
                [r["index"] for r in self.all_data_records], type=pa.int64()
            ),
            "task_index": pa.array(
                [r["task_index"] for r in self.all_data_records], type=pa.int64()
            ),
        })
        
        pq.write_table(table, data_dir / "file-000.parquet")
        print(f"  Wrote data parquet: {n} rows")
    
    def _finalize_videos(self) -> None:
        """Flush and close all streaming video writers."""
        for cam in self.cameras:
            stream = self._video_streams[cam]
            container = self._video_writers[cam]
            
            # Flush the encoder
            for packet in stream.encode():
                container.mux(packet)
            container.close()
            
            print(f"  Wrote {cam} video: {self._video_frame_counts[cam]} frames")
    
    def _write_info_json(self) -> None:
        """Write meta/info.json matching LeRobot v3.0 format."""
        meta_dir = self.output_path / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        
        # Build observation.state feature
        obs_state_feature = {
            "dtype": "float32",
            "names": self.state_names if self.state_names else [f"motor_{i}" for i in range(self.state_dim)],
            "shape": [self.state_dim],
        }
        
        # Build action feature
        action_feature = {
            "dtype": "float32",
            "names": self.action_names if self.action_names else [f"motor_{i}" for i in range(self.action_dim)],
            "shape": [self.action_dim],
        }
        
        # Match original LeRobot field order: action, observation.state, cameras, scalars
        features = {
            "action": action_feature,
            "observation.state": obs_state_feature,
        }
        
        # Add video features with per-camera dimensions
        for cam in self.cameras:
            cam_h, cam_w = self.camera_dims[cam]
            features[cam] = {
                "dtype": "video",
                "shape": [cam_h, cam_w, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.height": cam_h,
                    "video.width": cam_w,
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": self.fps,
                    "video.channels": 3,
                    "has_audio": False,
                },
            }
        
        # Scalar features
        features["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
        features["frame_index"] = {"dtype": "int64", "shape": [1], "names": None}
        features["episode_index"] = {"dtype": "int64", "shape": [1], "names": None}
        features["index"] = {"dtype": "int64", "shape": [1], "names": None}
        features["task_index"] = {"dtype": "int64", "shape": [1], "names": None}
        
        # Estimate file sizes
        data_size_bytes = 0
        if self.output_path.joinpath("data").exists():
            for f in self.output_path.joinpath("data").rglob("*.parquet"):
                data_size_bytes += f.stat().st_size
        data_size_mb = round(data_size_bytes / 1024 / 1024)
        video_size_mb = 0
        if self.output_path.joinpath("videos").exists():
            for f in self.output_path.joinpath("videos").rglob("*.mp4"):
                video_size_mb += f.stat().st_size
            video_size_mb = round(video_size_mb / 1024 / 1024)
        
        info = {
            "codebase_version": "v3.0",
            "robot_type": self.robot_type,
            "total_episodes": self.episode_count,
            "total_frames": self.global_index,
            "total_tasks": 1,
            "chunks_size": 1000,
            "data_files_size_in_mb": data_size_mb,
            "video_files_size_in_mb": video_size_mb,
            "fps": self.fps,
            "splits": {"train": f"0:{self.episode_count}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features,
        }
        
        with open(meta_dir / "info.json", "w") as f:
            json.dump(info, f, indent=4)
    
    def _write_episodes_parquet(self) -> None:
        """Write meta/episodes parquet."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        
        episodes_dir = self.output_path / "meta" / "episodes" / "chunk-000"
        episodes_dir.mkdir(parents=True, exist_ok=True)
        
        # Build episode records with video metadata
        records = []
        for ep in self.episode_metadata:
            record = {
                "episode_index": ep["episode_index"],
                "length": ep["length"],
                "tasks": ep["tasks"],
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": ep["dataset_from_index"],
                "dataset_to_index": ep["dataset_to_index"],
            }
            
            # Add video metadata for each camera
            for cam in self.cameras:
                record[f"videos/{cam}/chunk_index"] = 0
                record[f"videos/{cam}/file_index"] = 0
                record[f"videos/{cam}/from_timestamp"] = ep["video_from_timestamp"]
                record[f"videos/{cam}/to_timestamp"] = ep["video_to_timestamp"]
            
            records.append(record)
        
        df = pd.DataFrame(records)
        table = pa.Table.from_pandas(df)
        pq.write_table(table, episodes_dir / "file-000.parquet")
    
    def _write_stats_json(self) -> None:
        """Write meta/stats.json with dataset statistics."""
        meta_dir = self.output_path / "meta"
        
        states = np.array([r["observation.state"] for r in self.all_data_records])
        actions = np.array([r["action"] for r in self.all_data_records])
        
        stats = {
            "observation.state": {
                "min": states.min(axis=0).tolist(),
                "max": states.max(axis=0).tolist(),
                "mean": states.mean(axis=0).tolist(),
                "std": states.std(axis=0).tolist(),
            },
            "action": {
                "min": actions.min(axis=0).tolist(),
                "max": actions.max(axis=0).tolist(),
                "mean": actions.mean(axis=0).tolist(),
                "std": actions.std(axis=0).tolist(),
            },
        }
        
        with open(meta_dir / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)
    
    def _write_tasks_parquet(self) -> None:
        """Write meta/tasks.parquet."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        
        meta_dir = self.output_path / "meta"
        
        tasks_df = pd.DataFrame([{
            "task_index": 0,
            "task": self.task_description,
        }])
        
        table = pa.Table.from_pandas(tasks_df)
        pq.write_table(table, meta_dir / "tasks.parquet")
    
    def _write_annotations(self) -> None:
        """Write annotations to meta/annotations/."""
        if not self.annotations:
            return
        
        ann_dir = self.output_path / "meta" / "annotations"
        
        for ep_idx, ann_data in self.annotations.items():
            # Write sparse annotations
            if ann_data.get("sparse"):
                sparse_dir = ann_dir / "sparse"
                sparse_dir.mkdir(parents=True, exist_ok=True)
                with open(sparse_dir / f"episode_{ep_idx}.json", "w") as f:
                    json.dump(ann_data["sparse"], f, indent=2)
            
            # Write dense annotations
            if ann_data.get("dense"):
                dense_dir = ann_dir / "dense"
                dense_dir.mkdir(parents=True, exist_ok=True)
                
                # Build dense data with available fields
                dense_data = {}
                dense = ann_data["dense"]
                
                # Human-readable labels
                if "predicate_labels" in dense:
                    dense_data["predicate_labels"] = dense["predicate_labels"]
                if "skill_labels" in dense:
                    dense_data["skill_labels"] = dense["skill_labels"]
                
                # Multi-hot predicate vector (useful since multiple predicates can be true)
                # Note: skill_labels_vector is NOT saved - skills are one-hot, 
                # reconstruct from skill name + label_config.json's skill_index_map
                if "predicate_labels_vector" in dense:
                    dense_data["predicate_labels_vector"] = dense["predicate_labels_vector"]
                
                # Task progress (0.0 to 1.0 linear progress through episode)
                if "task_progress" in dense:
                    dense_data["task_progress"] = dense["task_progress"]
                
                with open(dense_dir / f"episode_{ep_idx}.json", "w") as f:
                    json.dump(dense_data, f, indent=2)
    
    def _write_readme(self) -> None:
        """Write README.md dataset card with YAML frontmatter for HF Dataset Viewer."""
        readme_content = f"""---
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/**/*.parquet
---

# {self.output_path.name}

{self.task_description}

- **Robot**: {self.robot_type}
- **FPS**: {self.fps}
- **Episodes**: {self.episode_count}
- **Total frames**: {self.global_index}
- **Format**: LeRobot v3.0
"""
        with open(self.output_path / "README.md", "w") as f:
            f.write(readme_content)

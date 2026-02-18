#!/usr/bin/env python3
"""
Run inference with a trained policy on the SO101 Follower robot.
Uses rich library for a clean, live-updating terminal dashboard.

Data flow:
- Current (sensors): Robot's actual joint positions from encoders
- Policy (prediction): Raw output from the neural network
- Sent (to motors): Final command after processing (may be same as policy output)
- Delta: Difference between sent command and current position
"""

import argparse
import logging
import shutil
import signal
import sys
import time
import threading
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.text import Text

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor import make_default_processors
from lerobot.robots.utils import make_robot_from_config
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.utils.control_utils import predict_action, init_keyboard_listener
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import get_safe_torch_device, init_logging

# ============================================================================
# Configuration - Adjust these parameters
# ============================================================================

# Dataset and policy paths
EVAL_DATASET_DIR = "./datasets/eval_pick_cube"
POLICY_PATH = "outputs/train/diffusion_pick_cube/checkpoints/last/pretrained_model"

# Recording parameters
FPS = 30
EPISODE_TIME_SEC = 60     # Duration per episode (adjust as needed)
TASK_DESCRIPTION = "Pick up the cube"

# Dataset configuration
DATASET_REPO_ID = "benedictquartey/eval_pick_cube"
PUSH_TO_HUB = False
PRIVATE = True

# Robot configuration
ROBOT_PORT = "/dev/tty.usbmodem5AB01807441"
ROBOT_ID = "benbot_follower_arm"

# Camera configuration
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Display options
DISPLAY_DATA = False

# ============================================================================
# Global stop flag for Ctrl+C
# ============================================================================

STOP_REQUESTED = False

def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully."""
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print("\n[Ctrl+C pressed - stopping after current frame...]")

signal.signal(signal.SIGINT, signal_handler)

# ============================================================================
# Denoising Progress Tracker
# ============================================================================

class DenoisingProgressTracker:
    """Track denoising progress and update dashboard via callback."""
    
    def __init__(self, policy, live_display, dashboard_updater, refresh_rate: float = 0.03):
        self.policy = policy
        self.live_display = live_display
        self.dashboard_updater = dashboard_updater
        self.refresh_rate = refresh_rate
        self._stop_event = threading.Event()
        self._thread = None
        self.current_progress = None  # (current, total) or None
        
    def _get_progress(self):
        """Get current denoising progress from policy's diffusion model."""
        try:
            diffusion = getattr(self.policy, 'diffusion', None)
            if diffusion is None:
                return None, None
            current = getattr(diffusion, '_current_denoise_step', None)
            total = getattr(diffusion, '_total_denoise_steps', None)
            return current, total
        except Exception:
            return None, None
    
    def _monitor_loop(self):
        """Background loop that updates the dashboard with denoising progress."""
        last_step = -1
        while not self._stop_event.is_set():
            current, total = self._get_progress()
            if current is not None and total is not None and current != last_step:
                self.current_progress = (current, total)
                # Update the live dashboard
                self.live_display.update(self.dashboard_updater(self.current_progress))
                last_step = current
            time.sleep(self.refresh_rate)
    
    def start(self):
        """Start monitoring in background thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.current_progress = (0, 100)  # Initial state
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
    
    def stop(self):
        """Stop the monitoring thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        self.current_progress = None

# ============================================================================
# Rich Dashboard
# ============================================================================

console = Console()


def create_dashboard(
    episode: int,
    total_episodes: int,
    elapsed: float,
    total_time: float,
    frame: int,
    joint_names: list[str],
    obs_state: dict | None,
    policy_output: dict | None,
    action_sent: dict | None,
    task: str,
    policy_info: dict | None,
    queue_preview: str | None,
    status: str = "Running",
    denoise_progress: tuple[int, int] | None = None,  # (current_step, total_steps)
) -> Table:
    """Create a rich table dashboard for policy inference.
    
    Data flow:
    - obs_state: Current robot joint positions (from sensors)
    - policy_output: Raw neural network prediction
    - action_sent: Final command sent to motors (after processing)
    """
    
    # Main layout
    table = Table(title=f"🤖 Policy Inference Dashboard", show_header=False, expand=True)
    table.add_column("Content", justify="left")
    
    # Status section
    status_text = Text()
    status_text.append(f"Episode: ", style="bold")
    status_text.append(f"{episode}/{total_episodes}  ", style="cyan")
    status_text.append(f"Time: ", style="bold")
    status_text.append(f"{elapsed:.1f}s / {total_time:.0f}s  ", style="green")
    status_text.append(f"Frame: ", style="bold")
    status_text.append(f"{frame}  ", style="yellow")
    status_text.append(f"Status: ", style="bold")
    status_text.append(f"{status}", style="green bold" if status == "Running" else "red bold")
    
    table.add_row(status_text)
    table.add_row("")
    
    # Progress bar (capped at 100%)
    progress = min(elapsed / total_time, 1.0) if total_time > 0 else 0
    bar_width = 50
    filled = int(bar_width * progress)
    bar = "█" * filled + "░" * (bar_width - filled)
    table.add_row(f"Progress: [{bar}] {progress*100:.1f}%")
    
    # Denoising progress bar (when inference is running)
    if denoise_progress is not None:
        current_step, total_steps = denoise_progress
        if total_steps > 0:
            denoise_pct = current_step / total_steps
            denoise_filled = int(bar_width * denoise_pct)
            denoise_bar = "█" * denoise_filled + "░" * (bar_width - denoise_filled)
            denoise_text = Text()
            denoise_text.append(f"Denoising: [{denoise_bar}] {denoise_pct*100:.0f}% ", style="cyan")
            denoise_text.append(f"({current_step}/{total_steps})", style="dim")
            table.add_row(denoise_text)
    table.add_row("")

    if policy_info:
        info_str = " | ".join(f"{key}: {value}" for key, value in policy_info.items())
        table.add_row(Text(f"Policy: {info_str}", style="dim"))
        table.add_row("")
    if queue_preview:
        table.add_row(Text(f"Action queue: {queue_preview}", style="dim"))
        table.add_row("")
    
    # Create joint state table with all three values
    joint_table = Table(title="Joint States", show_header=True, header_style="bold magenta")
    joint_table.add_column("Joint", style="cyan", width=18)
    joint_table.add_column("Current\n(sensors)", justify="right", style="yellow", width=12)
    joint_table.add_column("Policy\n(prediction)", justify="right", style="magenta", width=12)
    joint_table.add_column("Sent\n(to motors)", justify="right", style="green", width=12)
    joint_table.add_column("Delta", justify="right", style="red", width=10)
    
    for name in joint_names:
        # Current position from robot sensors
        if obs_state is not None and name in obs_state:
            current = obs_state[name]
            current_str = f"{current:.2f}"
        else:
            current = None
            current_str = "---"
        
        # Raw policy prediction
        if policy_output is not None and name in policy_output:
            policy_val = policy_output[name]
            policy_str = f"{policy_val:.2f}"
        else:
            policy_str = "---"
        
        # Final command sent to motors
        if action_sent is not None and name in action_sent:
            sent = action_sent[name]
            sent_str = f"{sent:.2f}"
        else:
            sent = None
            sent_str = "---"
        
        # Delta between current and sent
        if current is not None and sent is not None:
            delta = sent - current
            delta_str = f"{delta:+.2f}"
        else:
            delta_str = "---"
        
        joint_table.add_row(name, current_str, policy_str, sent_str, delta_str)
    
    table.add_row(joint_table)
    table.add_row("")
    table.add_row(Text(f"📝 Task: {task}", style="italic"))
    table.add_row(Text("Press Ctrl+C to stop early", style="dim"))
    
    return table


# ============================================================================
# Main Inference Loop
# ============================================================================

def run_inference(episode_time: int = EPISODE_TIME_SEC):
    """Run policy inference with rich dashboard."""
    
    init_logging()
    console.print("[bold cyan]Starting Policy Inference[/bold cyan]")
    console.print(f"[dim]Duration: {episode_time}s[/dim]")
    
    # Clear existing eval dataset folder if it exists
    eval_path = Path(EVAL_DATASET_DIR)
    if eval_path.exists():
        console.print(f"[yellow]Clearing existing eval folder: {EVAL_DATASET_DIR}[/yellow]")
        shutil.rmtree(eval_path)
    
    # Load policy config
    console.print(f"[cyan]Loading policy from: {POLICY_PATH}[/cyan]")
    policy_cfg = PreTrainedConfig.from_pretrained(POLICY_PATH)
    policy_cfg.pretrained_path = POLICY_PATH
    policy_cfg.device = "mps"
    
    # Create camera and robot config
    camera_config = {
        "hand_eye": OpenCVCameraConfig(
            index_or_path=CAMERA_INDEX,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            fps=CAMERA_FPS,
        )
    }
    
    robot_config = SOFollowerRobotConfig(
        port=ROBOT_PORT,
        id=ROBOT_ID,
        cameras=camera_config,
        use_degrees=False,
    )
    
    # Initialize robot
    console.print(f"[cyan]Initializing robot: {ROBOT_ID}[/cyan]")
    robot = make_robot_from_config(robot_config)
    
    # Create processors
    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
    
    # Get features
    from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
    from lerobot.datasets.utils import combine_feature_dicts
    
    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=True,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True,
        ),
    )
    
    # Create dataset
    console.print(f"[cyan]Creating dataset: {DATASET_REPO_ID}[/cyan]")
    dataset = LeRobotDataset.create(
        repo_id=DATASET_REPO_ID,
        fps=FPS,
        root=EVAL_DATASET_DIR,
        robot_type=robot.name,
        features=dataset_features,
        use_videos=True,
        image_writer_processes=0,
        image_writer_threads=4 * len(robot.cameras),
    )
    
    # Create policy
    console.print("[cyan]Loading policy model...[/cyan]")
    policy = make_policy(policy_cfg, ds_meta=dataset.meta)
    
    # Create pre/post processors
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=POLICY_PATH,
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={
            "device_processor": {"device": "mps"},
        },
    )
    
    # Initialize keyboard listener
    listener, events = init_keyboard_listener()
    
    # Connect robot
    console.print("[green]Connecting to robot...[/green]")
    robot.connect()
    
    try:
        policy_info: dict[str, str | int] = {}
        queue_preview = None
        if hasattr(policy, "config"):
            if hasattr(policy.config, "horizon"):
                policy_info["Horizon"] = policy.config.horizon
            if hasattr(policy.config, "n_action_steps"):
                policy_info["Action steps"] = policy.config.n_action_steps
            if hasattr(policy.config, "n_obs_steps"):
                policy_info["Obs steps"] = policy.config.n_obs_steps
            denoise_steps = getattr(policy.config, "num_inference_steps", None)
            if denoise_steps is None:
                denoise_steps = getattr(getattr(policy, "diffusion", None), "num_inference_steps", None)
            if denoise_steps is not None:
                policy_info["Denoising steps"] = denoise_steps
        
        # Get joint names from robot's action features (e.g., "shoulder_pan.pos", "gripper.pos")
        joint_names = list(robot.action_features.keys())
        console.print(f"[cyan]Robot joints: {joint_names}[/cyan]")
        
        console.print("\n[bold green]Starting inference! Robot will move.[/bold green]\n")
        time.sleep(1)
        
        # State tracking - use dicts with joint names as keys
        current_obs_state: dict | None = None      # Current robot position (from sensors)
        current_policy_output: dict | None = None  # Raw policy prediction
        current_action_sent: dict | None = None    # Final command sent to motors
        frame_count = 0
        timestamp = 0.0  # Elapsed time in seconds
        start_episode_t = time.perf_counter()  # High-precision timer
        
        # Import utilities once
        from lerobot.datasets.utils import build_dataset_frame
        from lerobot.utils.constants import OBS_STR, ACTION
        from lerobot.policies.utils import make_robot_action
        
        # Shared state for denoising progress (updated by background thread)
        denoise_progress_state = {"progress": None}  # None or (current, total)
        
        # Dashboard updater function for the denoising tracker
        def make_dashboard_with_denoise(denoise_prog):
            return create_dashboard(
                episode=1,
                total_episodes=1,
                elapsed=timestamp,
                total_time=episode_time,
                frame=frame_count,
                joint_names=joint_names,
                obs_state=current_obs_state,
                policy_output=current_policy_output,
                action_sent=current_action_sent,
                task=TASK_DESCRIPTION,
                policy_info=policy_info,
                queue_preview=queue_preview,
                status="Denoising..." if denoise_prog else "Running",
                denoise_progress=denoise_prog,
            )
        
        with Live(create_dashboard(1, 1, 0, episode_time, 0, joint_names, None, None, None, TASK_DESCRIPTION, policy_info, queue_preview), 
                  refresh_per_second=30, console=console) as live:
            
            # Create denoising tracker with access to live display
            denoise_tracker = DenoisingProgressTracker(
                policy, live, make_dashboard_with_denoise, refresh_rate=0.02
            )
            
            # Main control loop - matches lerobot's record_loop timing
            # Loop while timestamp (elapsed time) < episode duration
            while timestamp < episode_time:
                start_loop_t = time.perf_counter()
                
                # Check for user exit (Ctrl+C or keyboard shortcuts)
                if STOP_REQUESTED:
                    console.print("\n[yellow]Stopping early due to Ctrl+C...[/yellow]")
                    break
                if events.get("exit_early", False) or events.get("stop_recording", False):
                    break
                
                # Get observation from robot
                obs = robot.get_observation()
                obs_processed = robot_observation_processor(obs)
                
                # Store the raw observation state (dict with joint names)
                # obs is like {"shoulder_pan.pos": -14.3, "shoulder_lift.pos": -71.9, ...}
                current_obs_state = {k: v for k, v in obs.items() if k in joint_names}
                
                # Build observation frame for dataset
                observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)
                
                # Track action queue behavior for diffusion-like policies
                queue_before = None
                if hasattr(policy, "_queues") and isinstance(getattr(policy, "_queues"), dict):
                    if ACTION in policy._queues:
                        queue_before = len(policy._queues[ACTION])

                # Start denoising progress tracker when new inference will happen
                will_denoise = queue_before is not None and queue_before == 0
                if will_denoise:
                    denoise_tracker.start()

                # Predict action using policy
                action_values = predict_action(
                    observation=observation_frame,
                    policy=policy,
                    device=get_safe_torch_device(policy.config.device),
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    use_amp=policy.config.use_amp,
                    task=TASK_DESCRIPTION,
                    robot_type=robot.robot_type,
                )
                
                # Stop denoising tracker
                if will_denoise:
                    denoise_tracker.stop()

                queue_after = None
                if queue_before is not None:
                    queue_after = len(policy._queues[ACTION])
                    policy_info["Queued actions"] = queue_after
                    policy_info["Chunk refresh"] = "yes" if queue_before == 0 else "no"

                    queue_values = list(policy._queues[ACTION])
                    preview_count = min(3, len(queue_values))  # Show first 3 actions
                    preview_items = []
                    for action in queue_values[:preview_count]:
                        # Move to CPU before converting to numpy
                        action_np = action.cpu().numpy().reshape(-1)
                        preview_items.append("[" + ", ".join(f"{v:.2f}" for v in action_np) + "]")
                    queue_preview = ", ".join(preview_items)
                    if len(queue_values) > preview_count:
                        queue_preview += ", ..."
                
                # Convert to robot action dict
                # act_processed_policy = raw policy output as RobotAction dict
                act_processed_policy = make_robot_action(action_values, dataset.features)
                
                # Store raw policy prediction (before any processing)
                current_policy_output = dict(act_processed_policy)
                
                # Apply processor (e.g., clipping, smoothing) to get final command
                robot_action_to_send = robot_action_processor((act_processed_policy, obs))
                
                # Store final command sent to motors
                current_action_sent = dict(robot_action_to_send)
                
                # Send to robot
                robot.send_action(robot_action_to_send)
                
                # Save frame to dataset
                action_frame = build_dataset_frame(dataset.features, act_processed_policy, prefix=ACTION)
                frame = {**observation_frame, **action_frame, "task": TASK_DESCRIPTION}
                dataset.add_frame(frame)
                
                frame_count += 1
                
                # Update dashboard with all three values
                live.update(create_dashboard(
                    episode=1,
                    total_episodes=1,
                    elapsed=timestamp,
                    total_time=episode_time,
                    frame=frame_count,
                    joint_names=joint_names,
                    obs_state=current_obs_state,
                    policy_output=current_policy_output,
                    action_sent=current_action_sent,
                    task=TASK_DESCRIPTION,
                    policy_info=policy_info,
                    queue_preview=queue_preview,
                    status="Running"
                ))
                
                # Maintain target FPS using precise sleep (matches lerobot's implementation)
                dt_s = time.perf_counter() - start_loop_t
                precise_sleep(max(1.0 / FPS - dt_s, 0.0))
                
                # Update timestamp at end of loop (elapsed time since episode start)
                timestamp = time.perf_counter() - start_episode_t
            
            # Final update
            final_timestamp = time.perf_counter() - start_episode_t
            live.update(create_dashboard(
                episode=1,
                total_episodes=1,
                elapsed=final_timestamp,
                total_time=episode_time,
                frame=frame_count,
                joint_names=joint_names,
                obs_state=current_obs_state,
                policy_output=current_policy_output,
                action_sent=current_action_sent,
                task=TASK_DESCRIPTION,
                policy_info=policy_info,
                queue_preview=queue_preview,
                status="Complete!"
            ))
        
        # Save episode
        console.print("\n[green]Saving episode...[/green]")
        dataset.save_episode()
        
        console.print(f"[bold green]✅ Episode complete! Saved {frame_count} frames to {EVAL_DATASET_DIR}[/bold green]")
    
    finally:
        console.print("[yellow]Disconnecting robot...[/yellow]")
        robot.disconnect()
        if listener is not None:
            listener.stop()
        console.print("[bold green]Done![/bold green]")


# ============================================================================
# Command Line Arguments
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run policy inference on SO101 robot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_policy_inference.py              # Run with default duration (60s)
  python run_policy_inference.py --time 30    # Run for 30 seconds
  python run_policy_inference.py -t 120       # Run for 2 minutes
        """
    )
    
    # Episode configuration
    parser.add_argument(
        "--time", "-t",
        type=int,
        default=EPISODE_TIME_SEC,
        help=f"Episode duration in seconds (default: {EPISODE_TIME_SEC})"
    )
    
    return parser.parse_args()


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    """Main entry point."""
    args = parse_args()
    
    console.print(f"\n[bold]Policy Inference Script[/bold]")
    console.print(f"[dim]Policy: {Path(POLICY_PATH).name} | Duration: {args.time}s[/dim]\n")
    
    run_inference(episode_time=args.time)


if __name__ == "__main__":
    main()

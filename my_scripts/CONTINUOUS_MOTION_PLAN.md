# Continuous Motion Implementation Plan

## Goal
Eliminate the inference pause in robot motion by decoupling action prediction from execution, achieving smooth continuous motion like the original Diffusion Policy paper.

---

## Current Architecture Analysis

### How It Works Now (Synchronous)
```
Frame Loop (30 FPS target):
  1. Get observation from robot
  2. Call predict_action() → BLOCKS for ~500ms (100 denoising steps)
  3. Execute ONE action from the 8-action chunk
  4. Repeat until chunk empty
  5. New inference → PAUSE
```

**Problem**: Robot stops moving during inference (~500ms every 8 frames)

### Key Parameters (from config.json)
- `horizon`: 16 (prediction window)
- `n_action_steps`: 8 (actions executed per chunk)
- `n_obs_steps`: 2 (observation history)
- `num_inference_steps`: 16 (denoising iterations, was 100)
- `FPS`: 30 (control loop frequency)

### Timing Analysis
- At 30 FPS: 8 actions = 266ms of execution
- With 16 denoising steps: ~200ms inference time
- With 100 denoising steps: ~500ms inference time
- **Current behavior**: 266ms motion → 500ms pause → repeat

---

## Solution Options

### Option A: Custom Async Loop (Threaded)
Run inference in a background thread while execution continues from a shared queue.

### Option B: Interpolation
Generate intermediate waypoints between predicted actions for smoother motion at higher frequency.

### Option C: Combined (Recommended)
Use threaded async inference + interpolation for maximum smoothness.

---

## Option A: Custom Async Loop

### Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                    Main Process                              │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────────────┐       ┌─────────────────────────────┐  │
│  │ Inference Thread │       │     Execution Thread        │  │
│  │                  │       │     (Main Loop)             │  │
│  │  1. Wait for     │       │                             │  │
│  │     trigger      │ ───── │  1. Get observation         │  │
│  │                  │       │  2. Send observation to     │  │
│  │  2. Run policy   │       │     inference thread        │  │
│  │     inference    │       │  3. Pop action from queue   │  │
│  │                  │       │  4. Send action to robot    │  │
│  │  3. Push actions │ ───── │  5. Check queue level       │  │
│  │     to queue     │       │  6. Trigger new inference   │  │
│  │                  │       │     if queue < threshold    │  │
│  └────────┬─────────┘       └──────────────┬──────────────┘  │
│           │                                │                 │
│           └──────────┬─────────────────────┘                 │
│                      │                                       │
│              ┌───────▼───────┐                              │
│              │  Action Queue  │                              │
│              │  (Thread-safe) │                              │
│              │                │                              │
│              │  [a1, a2, a3,  │                              │
│              │   a4, a5, ...]  │                              │
│              └────────────────┘                              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Implementation Steps

#### Step 1: Create Thread-Safe Action Queue
```python
from queue import Queue
from threading import Thread, Event, Lock

class ActionQueue:
    def __init__(self, maxsize: int = 100):
        self._queue = Queue(maxsize=maxsize)
        self._lock = Lock()
    
    def put(self, action: dict):
        """Add action to queue (from inference thread)"""
        self._queue.put(action)
    
    def get(self) -> dict | None:
        """Get next action (from execution thread)"""
        try:
            return self._queue.get_nowait()
        except Empty:
            return None
    
    def size(self) -> int:
        return self._queue.qsize()
    
    def is_below_threshold(self, threshold: float = 0.5, chunk_size: int = 8) -> bool:
        """Check if queue needs refilling"""
        return self.size() / chunk_size <= threshold
```

#### Step 2: Create Inference Thread
```python
class InferenceThread:
    def __init__(self, policy, preprocessor, postprocessor, action_queue, device):
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.action_queue = action_queue
        self.device = device
        
        self._observation_queue = Queue(maxsize=1)  # Latest observation
        self._stop_event = Event()
        self._thread = None
    
    def submit_observation(self, observation: dict):
        """Called by main thread when new observation available"""
        # Replace old observation with new one (non-blocking)
        try:
            self._observation_queue.get_nowait()
        except Empty:
            pass
        self._observation_queue.put(observation)
    
    def _inference_loop(self):
        """Background inference loop"""
        while not self._stop_event.is_set():
            try:
                # Wait for observation (with timeout to check stop event)
                observation = self._observation_queue.get(timeout=0.1)
                
                # Run inference
                with torch.inference_mode():
                    obs_processed = self.preprocessor(observation)
                    action_chunk = self.policy.select_action(obs_processed)
                    action_chunk = self.postprocessor(action_chunk)
                
                # Push all actions to queue
                # action_chunk shape: (n_action_steps, action_dim)
                for i in range(action_chunk.shape[0]):
                    action_tensor = action_chunk[i]
                    self.action_queue.put(action_tensor)
                    
            except Empty:
                continue  # No observation, keep waiting
            except Exception as e:
                print(f"Inference error: {e}")
    
    def start(self):
        self._stop_event.clear()
        self._thread = Thread(target=self._inference_loop, daemon=True)
        self._thread.start()
    
    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
```

#### Step 3: Modify Main Control Loop
```python
def run_inference_async(episode_time: float):
    # ... setup code ...
    
    # Create shared action queue
    action_queue = ActionQueue(maxsize=100)
    
    # Create and start inference thread
    inference_thread = InferenceThread(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        action_queue=action_queue,
        device=device,
    )
    inference_thread.start()
    
    # Threshold for triggering new inference
    QUEUE_THRESHOLD = 0.5  # Start new inference when queue is 50% empty
    CHUNK_SIZE = policy.config.n_action_steps  # 8
    
    # Main execution loop
    while timestamp < episode_time:
        start_loop_t = time.perf_counter()
        
        # 1. Get observation
        obs = robot.get_observation()
        observation_frame = build_dataset_frame(...)
        
        # 2. Check if we need new inference
        if action_queue.is_below_threshold(QUEUE_THRESHOLD, CHUNK_SIZE):
            inference_thread.submit_observation(observation_frame)
        
        # 3. Execute action from queue
        action = action_queue.get()
        if action is not None:
            robot_action = make_robot_action(action, dataset.features)
            robot.send_action(robot_action)
        else:
            # Queue empty - hold last position or wait
            pass
        
        # 4. Maintain FPS
        dt_s = time.perf_counter() - start_loop_t
        precise_sleep(max(1.0 / FPS - dt_s, 0.0))
    
    inference_thread.stop()
```

### Key Design Decisions

1. **Queue Threshold**: Start new inference when queue is 50% empty (4 actions remaining at n_action_steps=8). This gives ~133ms buffer at 30 FPS.

2. **Observation Handling**: Use single-slot queue for observations - inference always uses the latest available observation.

3. **Fallback Strategy**: If queue empties (inference too slow), options:
   - Hold last commanded position
   - Repeat last action
   - Linear extrapolation from last 2 actions

4. **Action Timestamping**: Optionally track action timestamps for temporal aggregation when overlapping chunks arrive.

---

## Option B: Interpolation

### Architecture
```
Policy Output:          [a1, a2, a3, a4, a5, a6, a7, a8]  @ 30 FPS
                         │
Interpolation:           │
                         ▼
Interpolated Actions:   [a1, i1, i2, a2, i3, i4, a3, ...]  @ 90+ FPS
```

### Implementation Steps

#### Step 1: Add Interpolation Configuration
```python
# Configuration
INTERPOLATION_ENABLED = True
INTERPOLATION_FACTOR = 4  # 4x interpolation: 30 FPS → 120 FPS
EXECUTION_FPS = 120  # Execution frequency
```

#### Step 2: Create Interpolation Function
```python
import numpy as np

def interpolate_actions(
    action_queue: list[np.ndarray],
    interpolation_factor: int = 4
) -> list[np.ndarray]:
    """
    Linearly interpolate between actions in the queue.
    
    Args:
        action_queue: List of action arrays, each shape (action_dim,)
        interpolation_factor: Number of interpolated steps between each pair
    
    Returns:
        List of interpolated actions
    """
    if len(action_queue) < 2:
        return action_queue
    
    interpolated = []
    for i in range(len(action_queue) - 1):
        start = action_queue[i]
        end = action_queue[i + 1]
        
        # Add start action
        interpolated.append(start)
        
        # Add interpolated actions
        for j in range(1, interpolation_factor):
            alpha = j / interpolation_factor
            interp = start + alpha * (end - start)
            interpolated.append(interp)
    
    # Add final action
    interpolated.append(action_queue[-1])
    
    return interpolated


def cubic_interpolate_actions(
    action_queue: list[np.ndarray],
    interpolation_factor: int = 4
) -> list[np.ndarray]:
    """
    Cubic spline interpolation for smoother motion.
    Requires scipy.
    """
    from scipy.interpolate import CubicSpline
    
    if len(action_queue) < 4:
        return interpolate_actions(action_queue, interpolation_factor)
    
    actions = np.stack(action_queue)  # (n_actions, action_dim)
    n_actions = len(action_queue)
    
    # Original timestamps
    t_original = np.arange(n_actions)
    
    # New timestamps with interpolation
    n_interpolated = (n_actions - 1) * interpolation_factor + 1
    t_new = np.linspace(0, n_actions - 1, n_interpolated)
    
    # Interpolate each dimension
    interpolated = np.zeros((n_interpolated, actions.shape[1]))
    for dim in range(actions.shape[1]):
        cs = CubicSpline(t_original, actions[:, dim])
        interpolated[:, dim] = cs(t_new)
    
    return [interpolated[i] for i in range(n_interpolated)]
```

#### Step 3: Execution Loop with Interpolation
```python
def run_inference_with_interpolation(episode_time: float):
    # ... setup code ...
    
    execution_dt = 1.0 / EXECUTION_FPS  # e.g., 1/120 = 8.3ms
    inference_dt = 1.0 / FPS  # e.g., 1/30 = 33ms
    
    interpolated_queue = []
    last_inference_time = 0
    
    while timestamp < episode_time:
        start_loop_t = time.perf_counter()
        
        # Check if time for new inference
        if time.perf_counter() - last_inference_time >= inference_dt or len(interpolated_queue) == 0:
            # Get observation
            obs = robot.get_observation()
            observation_frame = build_dataset_frame(...)
            
            # Run inference (this will block, but we have buffered actions)
            action_chunk = predict_action(observation_frame, policy, ...)
            
            # Interpolate the new action chunk
            action_list = [action_chunk[i].cpu().numpy() for i in range(action_chunk.shape[0])]
            new_interpolated = interpolate_actions(action_list, INTERPOLATION_FACTOR)
            
            # Add to queue
            interpolated_queue.extend(new_interpolated)
            last_inference_time = time.perf_counter()
        
        # Execute next interpolated action
        if interpolated_queue:
            action = interpolated_queue.pop(0)
            robot_action = make_robot_action(torch.tensor(action), dataset.features)
            robot.send_action(robot_action)
        
        # Maintain execution FPS
        dt_s = time.perf_counter() - start_loop_t
        precise_sleep(max(execution_dt - dt_s, 0.0))
```

### Timing Analysis with Interpolation

**Without Interpolation (current)**:
- 8 actions at 30 FPS = 266ms motion
- Then ~200ms inference pause
- Effective duty cycle: 266/(266+200) = 57%

**With 4x Interpolation**:
- 8 actions → 32 interpolated actions
- 32 actions at 120 FPS = 266ms motion
- Inference runs in parallel (async) or during execution
- Can smooth over inference time

---

## Option C: Combined (Recommended)

### Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                                                              │
│  ┌─────────────────┐                                        │
│  │ Inference Thread │                                        │
│  │                  │                                        │
│  │  Run at ~3-5 Hz  │──────┐                                │
│  │  (when needed)   │      │                                │
│  └──────────────────┘      │                                │
│                            ▼                                │
│                   ┌────────────────┐                        │
│                   │  Raw Action    │                        │
│                   │  Queue         │                        │
│                   │  (8 actions)   │                        │
│                   └───────┬────────┘                        │
│                           │                                 │
│                           ▼                                 │
│                   ┌────────────────┐                        │
│                   │  Interpolation │                        │
│                   │  Module        │                        │
│                   │  (4x factor)   │                        │
│                   └───────┬────────┘                        │
│                           │                                 │
│                           ▼                                 │
│                   ┌────────────────┐                        │
│                   │  Interpolated  │                        │
│                   │  Action Queue  │                        │
│                   │  (32 actions)  │                        │
│                   └───────┬────────┘                        │
│                           │                                 │
│  ┌────────────────────────┼─────────────────────────────┐  │
│  │ Execution Thread       │                              │  │
│  │ (Main Loop @ 120 Hz)   ▼                              │  │
│  │                                                        │  │
│  │  1. Pop interpolated action                           │  │
│  │  2. Send to robot                                     │  │
│  │  3. Update dashboard                                  │  │
│  │  4. Sleep for 8.3ms                                   │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Timing with Combined Approach

| Parameter | Value |
|-----------|-------|
| Inference time | ~200ms (16 denoising steps) |
| Actions per chunk | 8 |
| Interpolation factor | 4 |
| Interpolated actions | 32 |
| Execution FPS | 120 Hz |
| Execution time per chunk | 266ms |
| Buffer margin | 66ms |

**Result**: Robot receives new position commands every 8.3ms (120 Hz), with inference happening asynchronously in the background.

---

## Implementation Checklist

### Phase 1: Basic Async (Option A)
- [ ] Create `ActionQueue` class with thread-safe operations
- [ ] Create `InferenceThread` class
- [ ] Modify `run_inference()` to use async architecture
- [ ] Add queue level monitoring to dashboard
- [ ] Test with 16 denoising steps
- [ ] Test fallback behavior when queue empties

### Phase 2: Add Interpolation (Option B)
- [ ] Add interpolation configuration parameters
- [ ] Implement `interpolate_actions()` function
- [ ] Implement `cubic_interpolate_actions()` (optional, smoother)
- [ ] Integrate interpolation into async pipeline
- [ ] Update dashboard to show interpolation status

### Phase 3: Combined & Polish (Option C)
- [ ] Combine async inference with interpolation
- [ ] Tune parameters:
  - [ ] Queue threshold (when to trigger inference)
  - [ ] Interpolation factor (smoothness vs. latency)
  - [ ] Execution FPS (motor update rate)
- [ ] Add performance metrics to dashboard:
  - [ ] Inference latency
  - [ ] Queue occupancy
  - [ ] Actual execution FPS
- [ ] Test edge cases:
  - [ ] Rapid scene changes
  - [ ] High inference latency
  - [ ] Queue underrun recovery

---

## Files to Modify

1. **`my_scripts/run_policy_inference.py`**
   - Add `ActionQueue` class
   - Add `InferenceThread` class
   - Add interpolation functions
   - Add `run_inference_async()` function
   - Add command-line args for mode selection

2. **`my_scripts/run_policy_inference.py` (dashboard)**
   - Add queue level visualization
   - Add async status indicators
   - Add interpolation info

3. **Configuration** (top of script)
   ```python
   # Async settings
   ASYNC_MODE = True
   QUEUE_THRESHOLD = 0.5
   
   # Interpolation settings
   INTERPOLATION_ENABLED = True
   INTERPOLATION_FACTOR = 4
   EXECUTION_FPS = 120
   ```

---

## Expected Results

| Metric | Current | With Async | With Interpolation | Combined |
|--------|---------|------------|-------------------|----------|
| Motion continuity | Choppy (pauses every 266ms) | Smooth | Smooth | Very smooth |
| Execution FPS | 30 Hz | 30 Hz | 120 Hz | 120 Hz |
| Inference blocking | Yes | No | Yes* | No |
| Latency to new prediction | 0ms | ~200ms | 0ms | ~200ms |
| Implementation complexity | Low | Medium | Low | Medium-High |

*Interpolation alone still blocks but provides buffer during inference

---

## References

- Original Diffusion Policy paper: 10 Hz prediction, 125 Hz interpolated execution
- LeRobot async inference: `src/lerobot/async_inference/robot_client.py`
- LeRobot action aggregation: `weighted_average` for overlapping chunks

---

## Next Steps

1. Start with **Phase 1** (basic async) to verify threading approach works
2. Add **Phase 2** (interpolation) for smoother motion
3. Combine and tune in **Phase 3**

The async approach is the key enabler - without it, interpolation just buffers the inevitable pause. With async, interpolation smooths the motion during the inference window.

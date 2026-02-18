# Skill Studio - Robot Task Annotation & Segmentation

A toolkit for annotating robot demonstrations with symbolic predicates and extracting skill segments. Works exclusively with **LeRobot dataset format**.

## Features

- **Data Annotation App**: Streamlit UI for manually annotating frames with predicates
- **VLM Auto-Annotation**: Automated annotation using vision-language models (GPT-4o)
- **Data Viewer App**: Visualize demonstrations with predicate/skill overlays
- **Segment Splitter**: Extract skill-based segments as standalone LeRobot datasets

## Data Format

This tool uses the [LeRobot dataset format](https://github.com/huggingface/lerobot):

```
my_dataset/
├── data/chunk-000/file-000.parquet    # State/action data
├── videos/.../file-000.mp4             # Camera observations
└── meta/
    ├── info.json                       # Dataset metadata
    ├── stats.json                      # Statistics
    ├── tasks.parquet                   # Task descriptions
    ├── episodes/chunk-000/file-000.parquet
    └── annotations/                    # Added by this tool
        ├── sparse/episode_N.json       # Keyframe annotations
        └── dense/episode_N.json        # Per-frame annotations
```

## Quick Start

### 1. Create a Configuration File

```yaml
# config/my_task/my_task_config.yaml
dataset_type: "lerobot"
dataset_path: "path/to/my_dataset"

# Predicates from PDDL files (recommended)
pddl_domain: "config/my_task/my_task_domain.pddl"
pddl_problem: "config/my_task/my_task_problem.pddl"

# Or define predicates directly:
# predicates:
#   - "is_open(gripper)"
#   - "is_closed(gripper)"
#   - "holding(object)"
#   - "placed(object)"

# Optional: VLM auto-annotation
# llm_model: "gpt-4o"
# prompts_path: "config/prompts.yaml"
```

### 2. Create a Skill Configuration File

```yaml
# config/my_task/my_task_skill_config.yaml
demo_subskills:
  approach_object:
    goal_state_in_demo:
      - "near(object1)"  # Use grounded predicate names from PDDL
  
  grasp_object:
    goal_state_in_demo:
      - "holding(object1)"
  
  place_object:
    goal_state_in_demo:
      - "placed(object1)"

# Optional: Define skill compositions (sequences of skills)
compositions:
  pick_and_place:
    segment_sequence:
      - "approach_object"
      - "grasp_object"
      - "place_object"
    reversed_segments: []  # Skills to play in reverse
  
  return_to_start:
    segment_sequence:
      - "place_object"
      - "approach_object"
    reversed_segments:
      - "place_object"  # This skill will be reversed
```

## Applications

### Data Annotation App

Manually annotate frames with predicates:

```bash
streamlit run data_annotator_app.py -- --config_file config/pick_cube/pick_cube_config.yaml
```

Enable VLM auto-annotation (requires `OPENAI_API_KEY` environment variable):

```bash
export OPENAI_API_KEY="your-api-key"
streamlit run data_annotator_app.py -- --config_file config/pick_cube/pick_cube_config.yaml --enable_automation
```

**Features:**
- Navigate frames with slider or keyframe buttons
- Add/remove predicates for each frame
- Save sparse annotations (keyframes only) or dense annotations (every frame)
- VLM auto-annotation with configurable frame skip and camera selection

### Data Viewer App

Visualize demonstrations with predicate/skill labels:

```bash
streamlit run data_viewer_app.py -- \
  --main_config config/pick_cube/pick_cube_config.yaml \
  --skill_config config/pick_cube/pick_cube_skill_config.yaml
```

**Features:**
- View frames with RGB images from all cameras
- See robot state (joint positions, end-effector pose)
- Display predicate or skill labels per frame
- Extract and view specific data segments by predicate or skill

### Segment Splitter

Extract skill segments as standalone LeRobot datasets:

```bash
python segment_splitter.py \
  --main_config config/pick_cube/pick_cube_config.yaml \
  --skill_config config/pick_cube/pick_cube_skill_config.yaml \
  --output_path ./segmented_data \
  --subskills \
  --save_preview
```


Add `--compositions` or `--subskills` to determine extraction mode:
- `--subskills`: Extract each skill as a separate dataset (default)
- `--compositions`: Extract skill sequences defined in the skill config

**Additional Options:**
- `--save_preview`: Generate MP4 video previews for each segment
- `--goal_buffer N`: Add N timesteps buffer to goal labels
- `--batch_size N`: Process N episodes at a time (default: 10)
- `--label_type [skills|predicates]`: Segmentation label type (default: skills)

**Output Structure:**
```
segmented_data/
├── skill_name/                    # Each skill as LeRobot dataset
│   ├── data/chunk-000/file-000.parquet
│   ├── videos/.../file-000.mp4
│   ├── meta/
│   │   ├── info.json
│   │   ├── stats.json
│   │   ├── tasks.parquet
│   │   ├── episodes/chunk-000/file-000.parquet
│   │   └── annotations/
│   │       ├── sparse/episode_N.json
│   │       └── dense/episode_N.json
│   └── previews/episode_N_view.mp4
├── symbol_maps.json               # Predicate/skill one-hot encodings
└── segment_start_distribution.json # Starting poses for each segment
```

## Example: Pick Cube Dataset

```bash
# Annotate the dataset
streamlit run data_annotator_app.py -- \
  --config_file config/pick_cube/pick_cube_config.yaml

# View the dataset with skill labels
streamlit run data_viewer_app.py -- \
  --main_config config/pick_cube/pick_cube_config.yaml \
  --skill_config config/pick_cube/pick_cube_skill_config.yaml

# Extract skill segments as separate LeRobot datasets
python segment_splitter.py \
  --main_config config/pick_cube/pick_cube_config.yaml \
  --skill_config config/pick_cube/pick_cube_skill_config.yaml \
  --output_path ./pick_cube_subskills \
  --subskills \
  --save_preview
```

## Example: Aloha Coffee Dataset

```bash
# Annotate the dataset
streamlit run data_annotator_app.py -- \
  --config_file config/aloha_coffee/aloha_coffee_config.yaml

# View the dataset with skill labels
streamlit run data_viewer_app.py -- \
  --main_config config/aloha_coffee/aloha_coffee_config.yaml \
  --skill_config config/aloha_coffee/aloha_coffee_skill_config.yaml
```

## Installation

```bash
pip install streamlit numpy pandas pyarrow imageio pyyaml pillow openai pydantic
pip install torch torchvision  # For video decoding
```

## Project Structure

```
├── data_annotator_app.py      # Streamlit annotation UI
├── data_viewer_app.py         # Streamlit viewer UI
├── segment_splitter.py        # Skill segment extraction
├── config/                    # Configuration files
│   ├── pick_cube/             # Example: pick cube task
│   │   ├── pick_cube_config.yaml
│   │   ├── pick_cube_skill_config.yaml
│   │   ├── pick_cube_domain.pddl
│   │   └── pick_cube_problem.pddl
│   ├── aloha_coffee/          # Example: aloha coffee task
│   │   ├── aloha_coffee_config.yaml
│   │   ├── aloha_coffee_skill_config.yaml
│   │   ├── aloha_coffee_domain.pddl
│   │   └── aloha_coffee_problem.pddl
│   └── prompts.yaml           # VLM prompts
└── utils/
    ├── demodata_classes.py    # Core data classes
    ├── segment_utils.py       # Segmentation utilities
    ├── lerobot_adapter.py     # LeRobot format I/O
    ├── annotator_app_utils.py # Annotator helpers
    ├── viewer_app_utils.py    # Viewer helpers
    ├── predicate_utils.py     # Predicate processing
    └── pddl_utils.py          # PDDL parsing
```

## License

Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

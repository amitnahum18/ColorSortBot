# ColorSortBot

**A physics-based robotic sorting project: from a single-arm grasping prototype to four Panda arms serving one shared industrial conveyor.**

[![ColorSortBot high-load shared conveyor](assets/final_high_load_hero.png)](videos/ColorSortBot_Evolution_30s.mp4)

[Watch the 30-second evolution film](videos/ColorSortBot_Evolution_30s.mp4) | [Measured showcase results](results/final/showcase_metrics.json) | [Full showcase report](results/final/showcase_report.md)

## What the final system does

Red, green and blue balls enter through one common inlet and travel along one contact-driven conveyor. Four physical Franka Panda arms operate in the same MuJoCo world. Each station picks a reachable ball and places it in the corresponding color bin. Gravity outfeed drains the bins; a physical body becomes reusable only after its discharge has been verified.

The shared-line dispatcher combines reachable pickup windows, arm availability and exclusive ball ownership. Balls can continue downstream when an upstream station is unavailable. The terminal end includes a passive catch tray. Joint limits, motion governors, collision/path checks and ownership guards remain enabled.

The final showcase extends the upstream buffer to a 7.2 m shared belt and uses a fixed pool of 15 reusable ball bodies. The belt is a periodic rigid-slat approximation driven by velocity actuators: contact and friction move the balls. Ball positions are initialized at the inlet and recycled after verified discharge; they are not rewritten to simulate transport.

This is a simulation and portfolio project, not a production-certified industrial system.

## Measured results

These are distinct workloads and layouts; their throughputs should not be treated as an equivalent benchmark.

| Configuration | Physical arms | Sample | Verified body reuses | Safety events / resets | Balls per simulated minute |
|---|---:|---:|---:|---:|---:|
| High-Load Showcase, shared conveyor | 4 | 20/20 sorted and discharged | 5 | 0 / 0 | **2.27** |
| Shared-conveyor acceptance | 4 | 30/30 sorted and discharged | 22 | 0 / 0 | **3.62** |
| Previous independent-station layout | 4 | 30/30 sorted and discharged | 22 | 0 / 0 | **22.52** |

The high-load pilot took 528.188 simulated seconds, including upstream filling, travel, scheduled input gaps and final discharge. It is a finite, paced batch workload, rather than a sustained throughput test. The 20 balls were distributed evenly: five sorts per arm.

Measured high-load peaks were **15 balls physically moving on the belt**, **four concurrent sorting tasks**, and **four simultaneously moving joint chains**. Four tasks overlapped for 4.333 seconds; four arm chains exceeded 0.08 rad/s for 3.366 seconds in total. A sorting task can include a real placement hold, so task concurrency and joint motion are reported separately.

The three-second opening excerpt contains four active sorting tasks throughout, seven belt balls, and at least three moving arm chains at every sample. It is actual state replay at 1x, with no extra balls, artificial arm motion or playback acceleration.

All three showcase attempts are documented: capacity 6 completed 12/12; capacity 10 stopped at an inherited eight-ticket software capacity guard before a pick; capacity 15 completed 20/20 after that bound was made consistent with the body pool. No replacement fourth pilot was run. The film presents selected excerpts, while the report preserves full-run outcomes.

Evidence:

- [Showcase metrics and all pilot outcomes](results/final/showcase_metrics.json)
- [Showcase report](results/final/showcase_report.md)
- [High-load configuration and exact arrival schedule](results/final/high_load_showcase_config.json)
- [Shared-line acceptance metrics](results/final/shared_conveyor_metrics.json)
- [Shared-line report](results/final/shared_conveyor_report.md)
- [Selected pilot: states, lifecycle, sorting log and scenes](results/showcase33/cap_15/4arms_20_seed42733015/)

## Architecture

```mermaid
flowchart LR
    Source[One inlet and bounded source] --> Belt[Contact-driven shared slat belt]
    Belt --> Dispatch[Reach windows and available arms]
    Dispatch --> Own[Exclusive ball ownership]
    Own --> Control[Phase controller and local-frame IK]
    Control --> Guard[Path checks and joint governors]
    Guard --> Physics[MuJoCo contacts and actuators]
    Physics --> Bin[Color-bin verification]
    Bin --> Drain[Gravity outfeed]
    Drain --> Verify[Discharge verification]
    Verify --> Pool[Fixed reusable body pool]
    Pool --> Source
```

Each arm uses the retained grasp, carry, place and return controllers. The manager allocates work; it does not replace the low-level safety checks. Spatially separated station workspaces and checked motions constrain inter-arm conflicts. The current physical implementation supports up to four arms. No claim of physically validated eight-arm operation is made.

### What uses machine learning?

Earlier development investigated behavior cloning and PPO residual corrections. The retained Stable Baselines3 PPO policy is an actor-critic MLP:

- Actor: `68 -> 48 -> 48 -> 12`.
- Critic: `68 -> 48 -> 48 -> 1`.
- Hidden activation: **Tanh**; output heads are linear.
- Total trainable parameters: **11,977**, including the Gaussian action log-standard-deviation parameters.

The final shared-conveyor and high-load runs use the existing engineered phase controller and inverse kinematics **with the PPO residual disabled**. The complete system was not trained end to end. Historical PPO checkpoints are retained for inspection and compatibility with the previous fallback; running the final shared line requires no training.

## Installation

The published environment was checked on Windows with **Python 3.12.3**, **MuJoCo 3.3.7** and CPU PyTorch. The exact direct dependency versions are in [requirements.txt](requirements.txt). A display and working OpenGL drivers are needed for interactive viewing and image/video rendering; headless physics does not open a viewer. Linux/macOS commands are provided, but those platforms have not been validated for this release.

### Windows / PowerShell

```powershell
git clone https://github.com/amitnahum18/ColorSortBot.git
cd ColorSortBot
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Activation is optional: the examples call the virtual environment interpreter directly, avoiding PowerShell execution-policy changes.

### Linux / macOS

```bash
git clone https://github.com/amitnahum18/ColorSortBot.git
cd ColorSortBot
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On macOS, install the platform PyTorch wheel instead of the CPU-index command above. MuJoCo's passive viewer on macOS must be launched with `mjpython`; use `.venv/bin/mjpython scripts/replay_showcase.py` for the replay. Package availability and native OpenGL setup depend on the host platform.

## Run the project

Run commands from the repository root. On Unix-like systems, replace `.\.venv\Scripts\python.exe` with `python` inside the activated environment.

### 1. Watch the final showcase interactively

```powershell
.\.venv\Scripts\python.exe scripts/replay_showcase.py
```

This opens a ten-second, real-time replay around the recorded four-arm overlap. It uses the saved MuJoCo coordinates and ball colors, rather than generating a new experiment. Close the viewer to stop.

```powershell
# Inspect the complete recorded 20-ball pilot at its original speed.
.\.venv\Scripts\python.exe scripts/replay_showcase.py --full

# Choose another interval, for example the dense feeding segment.
.\.venv\Scripts\python.exe scripts/replay_showcase.py --start 208.8 --duration 10

# Check the included scene/recording without opening a GUI.
.\.venv\Scripts\python.exe scripts/replay_showcase.py --check
```

### 2. Run a new shared-conveyor simulation

```powershell
.\.venv\Scripts\python.exe task_shared_conveyor.py --arms 4 --count 10 --seed 42732031
```

This is a **new headless physical run** of the conservative shared-line configuration, with the original 5 m belt, eight reusable bodies and one inlet. It is different from the extended high-load showcase configuration. Choose `--arms 2`, `3` or `4`, and a ball count from `1` to `30`. It writes the generated scene, summary, sorting/lifecycle CSVs and a 30 Hz state recording under `results/shared_conveyor/`.

```powershell
# A short contact-driven transport probe.
.\.venv\Scripts\python.exe task_shared_conveyor.py --arms 2 --transport
```

Line filling and downstream travel take real simulation time. Headless does not imply accelerated playback or a fast wall-clock run. Simulation throughput is `sorted balls * 60 / complete simulated run duration`, not wall-clock processing speed. Runtime depends on CPU and workload. Avoid repeating the full pilots merely to view the demo.

### 3. Previous multi-arm layout and two-arm fallback

```powershell
.\.venv\Scripts\python.exe run_demo.py --arms 4 --count 10 --headless
.\.venv\Scripts\python.exe run_demo.py --arms 2 --count 10 --viewer
```

`run_demo.py` runs the **previous independent-station layout**, not the final shared conveyor. It supports two, three or four physical arms. `--record` saves at most the first 20 simulated seconds. `--infinite` keeps that fallback layout running until Ctrl+C requests a graceful stop after the active wave. Infinite operation is not a newly validated high-load shared-line result.

The original two-arm release artifacts are kept in [results/final/two_arm_backup](results/final/two_arm_backup/). The previous shared-conveyor film is preserved at [evolution_before_showcase33.mp4](results/showcase33/cap_15/4arms_20_seed42733015/evolution_before_showcase33.mp4).

## Reproduce the high-load configuration and film

The selected high-load configuration is in `results/final/high_load_showcase_config.json`. Its scene, 30 Hz states and measured logs are included, so viewing and re-rendering require no new training or physics pilot.

```powershell
.\.venv\Scripts\python.exe scripts/render_showcase33.py --folder results/showcase33/cap_15/4arms_20_seed42733015 --preview
```

The preview option writes four camera previews and the hero image. Remove `--preview` to rebuild the canonical 30-second evolution film from the recorded states and included archival clips. This uses OpenGL and local FFmpeg through ImageIO, and can take time. The renderer preserves the previous film before replacing it. Output is 1920x1080, H.264 MP4, 30 FPS, exactly 900 frames.

For an intentional new high-load pilot, `task_high_load_showcase.py --cap 15` recreates the selected 20-ball workload on CPU. It is an experiment command, not the normal viewing entry point. It writes to a fixed seed-named evidence folder; **back up that folder or use a separate checkout before rerunning**, since its data files are overwritten. The capacity-10 software-bound fix is now in the source; the included stopped attempt remains the historical result, not a claim that a corrected capacity-10 pilot was tested.

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest test_task4f26 -v
.\.venv\Scripts\python.exe scripts/replay_showcase.py --check
```

The unit tests cover feeder scheduling, bounded capacity, ownership and conflict handling; they do not certify physical robot safety. Recorded lifecycle audits establish that body reuse followed sorted/discharged verification. Portfolio styling checks compare geometry/contact properties and body masses/inertias against the raw physical scene. Pilot counts, seeds, measured timing, video source intervals and encoding checks are kept alongside the results.

No new training is needed. Full historical training datasets, bulk 1 kHz traces, temporary frames, caches and the Python environment are excluded from this Git repository. A dependency closure of legacy task modules is retained at the root because the verified controllers use direct imports and isolated source adapters; renaming those modules would break compatibility.

## Repository layout

```text
ColorSortBot/
|-- README.md
|-- requirements.txt
|-- task_shared_conveyor.py       # Shared physical line and dispatcher
|-- task_high_load_showcase.py    # Isolated showcase configuration
|-- task_final_multi.py           # Up to four physical arms / fallback setup
|-- run_demo.py                   # Previous independent-station demo
|-- task4f*.py                    # Retained controller and manager dependencies
|-- scripts/                      # Replay, rendering and result aggregation
|-- assets/                       # Hero images and generated label textures
|-- videos/                       # Final 30-second portfolio movie
|-- vendor/                       # Licensed Panda model and meshes
|-- results/final/                # Reports, configurations and measured summaries
|-- results/showcase33/           # All three showcase attempts and replay states
|-- results/shared_conveyor/      # Shared-line acceptance evidence
|-- results/task3/                # Required frozen scenes, checkpoints, archival clips
```

## Troubleshooting

- **Missing module:** install `requirements.txt` using the same interpreter used to run the project. Do not mix the system Python and `.venv`.
- **Viewer/OpenGL error:** use a desktop session with working graphics drivers. Use `--check` to validate replay data without a window; use the headless shared-line command for physics only.
- **Missing mesh or texture:** keep the repository directories intact. Scene asset references are relative to their scene files; the vendored robot meshes must remain under `vendor/`.
- **Slow startup or low throughput:** the long conveyor has a conservative 0.02 m/s speed. The measured numbers include travel and scheduled input gaps. Do not substitute the independent-station 22.52 figure for shared-line performance.
- **Historical scripts need unavailable datasets:** only the release entry points above and their required assets are supported in this cleaned portfolio. Legacy dependencies are retained for compatibility, not as a complete research dataset distribution.

## Credits and scope

Created by **Amit Nahum**. The Franka Panda assets come from MuJoCo Menagerie; the upstream Apache 2.0 license, source commit and asset list are retained. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [vendor/SOURCE.json](vendor/SOURCE.json).

This repository contains small simulation acceptance samples. It does not establish hardware transfer, sustained industrial reliability, eight-arm physical validation or certification for operation around people.

# ColorSortBot

Physics-based robotic color sorting with two Franka Panda arms, MuJoCo, inverse kinematics, PPO grasp residuals, and engineered motion control.

![Verified two-arm scene](results/final/final_system.png)

## Project Overview

A personal robotics and machine learning research project. The released fallback sorts red, green, and blue balls with real simulated contacts, gravity outfeed, bounded body recycling, and continuous feeding. Three/four physical arms remain unimplemented; virtual scheduler checks do not establish physical multi-arm scalability.

## System Architecture

![Architecture](results/final/architecture.png)

```mermaid
flowchart LR
  Source[Bounded ticket source] --> Ownership[Arm and body ownership]
  Ownership --> Control[Phase controller + PPO residual]
  Control --> IK[IK and checked return paths]
  IK --> Physics[MuJoCo contacts and joint guards]
  Physics --> Verify[Verify sorted bin]
  Verify --> Drain[Gravity outfeed]
  Drain --> Recycle[Verify discharge then recycle]
  Recycle --> Ownership
```

## Inverse Kinematics

Cartesian phase goals are converted to joint targets. Reachability, joint limits, checked paths, and alternative return clearance waypoints constrain motion.

## Reinforcement Learning

The retained Stable Baselines3 PPO policy supplies bounded grasp-stage residuals blended with the engineered controller. Placement, lifecycle management, scheduling, gravity outfeed, and recycling are engineered. The entire system was not trained end to end. No new training is required for this release.

## Motion Optimization

The 4F.25D motion improvements and validated joint limits are retained. Earlier drain activation did not recover the throughput lost after outfeed integration.

## Multi-Arm Coordination

Two physical arms share one MuJoCo world and run in paired waves. Generic ownership and conflict managers have synthetic checks for eight virtual arms; the physical controller backend currently supports two only.

## Continuous Feeding and Recycling

Tickets are generated on demand with a bounded queue. Eight compiled ball bodies receive fresh ticket IDs. A body becomes reusable only after physical SORTED and DISCHARGED verification. Infinite operation supports Ctrl+C graceful stop after the active wave.

## Safety Constraints

Joint velocity/acceleration guards, contact checks, reachability and return-path validation remain enabled. No periodic whole-simulation reset is used during a run.

## Experimental Results

| Milestone | Physical arms | Sample | Throughput / simulated min |
|---|---:|---:|---:|
| 4F.27 before outfeed | 2 | 40/40 | 16.73 |
| 4F.27B physical outfeed | 2 | 20/20 | 14.18 |
| 4F.27C acceptance | 2 | 60/60 | 13.79 |

The 4F.27C sample recorded 44 body reuses, zero safety events and zero resets. These are historical measured results, not a fresh release acceptance run; seeds and scene conditions differ across milestones. Per-arm cycle/utilization data are in results/final/continuous_sorting_results.csv and arm_utilization.csv. This small sample is not industrial validation.

## Installation

Python 3.12 recommended. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Keep vendor robot assets, historical scene inputs, and retained checkpoints at their repository-relative paths. Legacy modules currently import across development stages; a flat source layout is intentionally retained to preserve replay compatibility.

## How to Run

```powershell
.venv\Scripts\python run_demo.py --headless --count 10 --seed 42727331
.venv\Scripts\python run_demo.py --viewer --count 10
.venv\Scripts\python run_demo.py --infinite --headless
.venv\Scripts\python run_demo.py --headless --count 10 --record
```

Use Ctrl+C for graceful infinite-mode stop. Only `--arms 2` is supported. A finite count ends after the requested balls discharge; `--record` captures a short excerpt, not the entire experiment. Outputs default to results/final/demo_run.

## Demo Video

[30-second evolution film](videos/ColorSortBot_Evolution_30s.mp4). Historical excerpts are labeled; movement is not sped up. The final scene uses the verified two-arm fallback.

## Limitations

Physical three/four-arm expansion is incomplete. Paired-wave scheduling limits independent dispatch; throughput remains below 16.73. Objects are initialized at feeder positions and parked only after verified physical discharge. No camera perception or hardware transfer is claimed. Large historical assets and checkpoints must be packaged separately if GitHub limits apply.

## Future Work

Refactor the physical backend for arbitrary arm IDs, verify three physical arms with shared collision checking, then test asynchronous dispatch. Retain the two-arm fallback throughout.

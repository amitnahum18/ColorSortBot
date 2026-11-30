# 4F.33 — High-Load Cinematic Showcase

## Measured outcome

Selected capacity: 15 physical ball bodies. 20/20 complete SORTED and DISCHARGED results, 5 verified reuses, zero reset/safety events. Full-run throughput **2.272 balls per simulated minute**, over 528.188 simulation seconds. This includes startup, upstream travel, scheduled supply gaps and final outfeed.

Observed peaks: 15 active bodies; 15 physically moving belt balls; 4 active sorting tasks; 4 moving arm chains. Four active sorting tasks overlapped for 4.333s; all four arm chains exceeded 0.08 rad/s for 3.366s. A task may include a genuine placement hold, so these are separate metrics.

Opening source excerpt: simulation 321.734–324.734s. Minimum active sorting tasks: 4; minimum simultaneously moving chains: 3; minimum belt balls: 7. No claim that four chains move continuously is made unless this measured minimum equals four.

Per-arm sorted counts: {'arm_a': 5, 'arm_b': 5, 'arm_c': 5, 'arm_d': 5}. Recycling audit: {'passed': True, 'verified_reuses': 5, 'unique_physical_bodies': 15}.

## All three physical attempts

| Capacity | Requested | Sorted | Outcome | Throughput / sim min |
|---:|---:|---:|---|---:|
| 6 | 12 | 12 | Completed | 1.666 |
| 10 | 16 | 0 | duplicate ticket or active pool capacity reached | Not measured |
| 15 | 20 | 20 | Completed | 2.272 |

The capacity-10 attempt stopped at 36.004s while registering the ninth body because the inherited lifecycle bound was eight. The failing attempt is preserved; it was not rerun. The bound was made consistent with the fixed 15-body pool for the third and final attempt. Collision/joint/grasp limits were untouched. No further pilots were performed.

## Configuration and physical authenticity

The isolated task_high_load_showcase.py adapter reuses task_shared_conveyor.py, its asynchronous reach-window dispatcher and the existing controllers. Only the input buffer length, compiled body capacity and source pacing change. The verified earlier scenes and runtime modules remain available. Upstream contact-driven slats are extended; the work zones, arm bases, bin outlets and their physics are retained. Source bodies are initialized at one inlet and moved by contacts. Bodies become reusable only after verified gravity outfeed. Exclusive ownership and the inlet occupancy interlock remain enabled.

The selected arrival schedule is preserved in high_load_showcase_config.json. It is a finite paced batch workload with real gaps, chosen to supply the downstream stations. It is not uniform continuous demand. Arm clocks, joint trajectories and simulation speed were not retimed for the film. Busy-task and moving-joint metrics are calculated from 30Hz state records; lifecycle events independently verify body reuse.

## Film and delivery

The 30-second film opens immediately on real final-system action. Five archival three-second excerpts show prototype, grasp, motion, two-arm coordination and four-arm scaling. Seconds 18–21 show actual high-load belt transport and feeding, followed by actual parallel sorting and a brief close-up. The final three seconds continue the simulation with the newly measured full-run results. An edit manifest records every source time. All excerpts play at 1x. Camera changes and short image dissolves add no bodies or robot motion.

MuJoCo renders the stored physical states; display materials/labels use the previous industrial skin. portfolio_physics_equivalence.json checks unchanged masses, inertias, geometry, contact masks and solver/contact parameters. Assets are resolved relative to each output scene. The local video pipeline was used because the HyperFrames npm tooling was unavailable in this environment. No unlicensed music was added.

Validated encoding: 900 frames, 30.0 seconds, [1920, 1080], 30.0 FPS, h264. Previous canonical movie: `results/showcase33/cap_15/4arms_20_seed42733015/evolution_before_showcase33.mp4`. Prior validated configurations and original hero remain intact. Temporary preview/QA frames from this task are removed after visual review.

No training, endurance tests, safety relaxation, artificial sorting animation or additional development cycle was performed. A failed software-capacity pilot is included above and is not counted as a sorting success.

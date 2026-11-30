# 4F.32 — Shared Industrial Conveyor

## Measured result

One four-arm acceptance run: 30/30 SORTED and DISCHARGED, no misses, 22 verified body reuses, zero safety events and zero whole-simulation resets. Throughput: 3.618 balls per simulated minute over 497.519 simulation seconds, including line filling and travel. Per-arm totals: {'arm_a': 8, 'arm_b': 8, 'arm_c': 7, 'arm_d': 7}. Peak overlapping task controllers: 3; measured simultaneously moving joint chains: 3. At least two arms physically moved together for 32.06 seconds in this run.

These figures are separate from the historical independent-station result of 22.52 balls/minute. This is one simulation sample, not industrial validation.

## Physical transport and dispatch

A single 5 m contact-driven belt loop has 25 rigid slats, each driven by a velocity actuator using the original transport friction and motor pattern. Slats recirculate at the terminal boundary; ball positions and velocities are never rewritten during belt travel. One source initializes only a free, discharge-verified pool body at x=0.18, y=-0.20. The next inlet arrival waits for space and a free body. No four-station feeding exists.

Unowned balls advance on the shared belt. Reach windows, arm HOME availability and exclusive body ownership determine pickup. A ball that passes a busy station's window can be routed downstream. The existing decision loop gained task admission for idle arms; its motion policy, grasp rules, joint limits, collision sampling and reference governors are retained. Expected finger contact permissions cover the conveyor's physical slat bodies only. Admission ends early enough to preserve the original episode timeout.

The near-side bin/chute assemblies were relocated outside the moving transport corridor, with table cutouts rebuilt by the existing builder. Gravity doors, chutes, contact properties, discharge verification and pool reuse rules are retained. A passive catch tray at the terminal is available for missed balls; no terminal miss occurred in acceptance.

The existing engineered local-frame controller is used for this shared-line run. Retained PPO checkpoints remain unchanged; no PPO residual or new training is used here. Destination preferences distribute load across stations; actual ownership is granted only inside a reachable pickup window, with downstream handoff if that window is missed.

## Checks and development record

The transport probe advanced a ball from x=0.18 to x=0.408 through contact friction. The two-arm pilot completed 10/10 with real concurrency, no safety event/reset. The four-arm pilots established all four stations, then concurrent task admission. Initial development attempts caught bin/pickup path interference, belt interception of a draining ball, and missing per-task initialization. Failed attempts are preserved in development_attempts.json and are not included in the acceptance statistics.

The fixed model has 102 bodies, including eight reusable balls. Independent lifecycle audit confirmed all 22 reassignments followed the prior ticket's SORTED and DISCHARGED events. Measured pickup travel ranged from 0.155 to 3.793 m from the common inlet. No RL training, safety-limit relaxation, endurance scan or robot skill optimization was performed.

## Portfolio delivery

shared_conveyor.xml is the tested physical model; shared_conveyor_portfolio.xml adds display-only labels/materials from 4F.31. The previous four-station release, video and hero are preserved. The updated evolution film remains 30 seconds with 15 seconds of actual shared-line simulation, shown from a wide isometric view and along the belt. The two excerpts retain simulation timing and live log-based counters. The README reports the new, slower shared-line throughput separately.

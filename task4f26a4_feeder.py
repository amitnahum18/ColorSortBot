"""Physical, stationary, staged feed with persistent MuJoCo integration state."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import task4f24b as dual
from task4f26 import ContinuousFeeder, ContinuousTaskManager, FeederConfig
from task4f26a4_env import ARMS, SCENE, make_start, pair, rollout_options


def physical_scene(path, count):
    tree = ET.parse(SCENE)
    root = tree.getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", os.path.relpath(
        (SCENE.parent/compiler.attrib["meshdir"]).resolve(), path.parent).replace("\\", "/"))
    world = root.find("worldbody")
    source = world.find("body[@name='ball_0']")
    world.remove(source)
    world.remove(world.find("body[@name='ball_1']"))
    for i in range(count):
        token = f"{i:04d}"
        body = deepcopy(source)
        body.set("name", "ball_" + token)
        # Unfed bodies remain dynamic on the distant ground.
        body.set("pos", f"{3.+.15*i} 1.5 -.698")
        body.find("freejoint").set("name", "ball_joint_" + token)
        body.find("geom").set("name", "ball_geom_" + token)
        world.append(body)
    tree.write(path, encoding="utf-8")
    return path


def run_feed(count, output, on_frame=None):
    feeder = ContinuousFeeder(FeederConfig(count, .75, 0., seed=42641400,
                                           feed_x_m=.34, start_time_s=.10))
    manager = ContinuousTaskManager(ARMS)
    rows = []
    completed = {arm: None for arm in ARMS}
    with tempfile.TemporaryDirectory(dir=output) as directory:
        scene = physical_scene(Path(directory)/"feeder.xml", count)
        sim = dual.DualArmSimulation(scene)
        for i, pending in enumerate(feeder.tickets):
            aid = ARMS[i % 2]
            while sim.data.time + 1e-9 < pending.arrival_time_s:
                sim.step(1, after_step=(lambda world: on_frame(world, {}, len(rows), "WAITING FOR FEED"))
                         if on_frame else None)
            due = feeder.emit_due(float(sim.data.time), 0)
            ticket, = due
            start = make_start("stationary", 501+i, aid, ticket.color, 0.)
            if aid == "arm_a":
                position = ticket.position_xyz_m
            else:
                base_a, rot_a = pair._base_frame(sim, "arm_a")
                base_b, rot_b = pair._base_frame(sim, "arm_b")
                position = base_b + rot_b @ rot_a.T @ (np.asarray(ticket.position_xyz_m)-base_a)
            start = replace(start, position=tuple(position))
            joint = sim.data.joint(f"ball_joint_{ticket.sequence:04d}")
            joint.qpos[:] = [*position, 1., 0., 0., 0.]
            joint.qvel[:] = 0.
            sim.model.geom(f"ball_geom_{ticket.sequence:04d}").rgba[:] = pair.RGBA[ticket.color]
            mujoco.mj_forward(sim.model, sim.data)
            start_s = float(sim.data.time)
            manager.register(ticket)
            if not manager.assign(ticket.ball_id, aid, start_s):
                raise RuntimeError("arm not ready at inlet")
            result = pair.run_pair_episode(**rollout_options(
                [start], live_sim=sim, live_ball_ids={aid: ticket.ball_id},
                physics_frame=(lambda world, states: on_frame(world, states, sum(r["success"] for r in rows),
                                                              f"{aid} {ticket.color} {ticket.ball_id}"))
                if on_frame else None))
            info = result["arms"][aid]
            end_s = float(sim.data.time)
            if info["success"]:
                manager.complete(ticket.ball_id, end_s)
            else:
                manager.mark_missed(ticket.ball_id, end_s, info["failure"])
            safety = result["safety_events"] or result["collision_events"] or result["predicted_path_stop"]
            rows.append(dict(count=count, sequence=i, ball_id=ticket.ball_id, arm=aid,
                             color=ticket.color, success=info["success"], failure=info["failure"],
                             start_s=start_s, end_s=end_s, cycle_s=end_s-start_s,
                             scheduled_s=ticket.arrival_time_s, wait_s=start_s-ticket.arrival_time_s,
                             arm_turnaround_s=None if completed[aid] is None else start_s-completed[aid],
                             effective_balls_min=60*(sum(r["success"] for r in rows) +
                                                     int(info["success"]))/end_s, safety_event=bool(safety),
                             safety_detail=safety, x_m=position[0], y_m=position[1], z_m=position[2],
                             cpu_s=result["cpu_s"], reset_count=0))
            if not info["success"] or safety:
                break
            completed[aid] = end_s
        for row in rows:
            inside, floor, speed = pair._inside_target(sim, row["ball_id"], row["arm"], row["color"])
            row["retained_in_bin"] = bool(inside and floor and speed < .025)
    return rows, feeder.events, manager.events

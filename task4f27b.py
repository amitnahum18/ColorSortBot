"""4F.27B physical bin drain, discharge verification and fixed-body recycling."""
from __future__ import annotations

import csv
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile
import time
import tracemalloc
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import task4f24b as dual
import task4f24c as pair
from task4f27 import (BoundedLifecycle, InfiniteTicketSource,
                      ReusableBodyPool, StreamTicket)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/task3/4f27/4f27b"
COLORS = pair.COLORS
ARMS = ("arm_a", "arm_b")
BIN_ORDER = [(a, c) for a in ARMS for c in COLORS]
GATE_PREFIX = "drain_gate_"


def _vec(text: str) -> np.ndarray:
    return np.fromstring(text, sep=" ", dtype=float)


def _cut_table_openings(world, bins):
    table = next((g for g in list(world) if g.tag == "geom" and g.get("name") == "worktable"), None)
    if table is None:
        raise RuntimeError("pair scene is missing its worktable")
    center, half = _vec(table.get("pos", ".25 0 .04")), _vec(table.get("size", ".85 .8 .04"))
    xlo, xhi, ylo, yhi = center[0]-half[0], center[0]+half[0], center[1]-half[1], center[1]+half[1]
    holes = []
    for arm, color, body, sign in bins:
        p = _vec(body.get("pos", "0 0 0"))
        if sign < 0:
            ya, yb = ylo, p[1]+.15
        else:
            ya, yb = p[1]-.15, yhi
        holes.append((max(xlo,p[0]-.095),min(xhi,p[0]+.095),max(ylo,ya),min(yhi,yb)))
    world.remove(table)
    ys=sorted({ylo,yhi,*[v for h in holes for v in (h[2],h[3])]})
    index=0
    for ya,yb in zip(ys,ys[1:]):
        if yb-ya < 1e-6: continue
        ym=(ya+yb)/2
        spans=sorted((h[0],h[1]) for h in holes if h[2] < ym < h[3])
        merged=[]
        for a,b in spans:
            if merged and a <= merged[-1][1]+1e-6: merged[-1]=(merged[-1][0],max(merged[-1][1],b))
            else: merged.append((a,b))
        cursor=xlo
        for a,b in merged+[(xhi,xhi)]:
            if a-cursor > .008:
                ET.SubElement(world,"geom",name=f"outfeed_table_panel_{index}",type="box",
                    pos=f"{(cursor+a)/2:.5f} {(ya+yb)/2:.5f} {center[2]:.5f}",
                    size=f"{(a-cursor)/2:.5f} {(yb-ya)/2:.5f} {half[2]:.5f}",
                    rgba=table.get("rgba",".27 .31 .36 1"),friction=table.get("friction",".8 .005 .0001"),
                    solref=table.get("solref",".004 1"))
                index+=1
            cursor=max(cursor,b)


def build_outfeed_scene(path: Path, pool_size: int = 8) -> Path:
    """Build an isolated scene: hinged gravity doors, six divided outfeed chutes.

    The original pair scene and its bins are never edited. Ball mass, ball
    geometry, contact/friction parameters, robot limits and safety code remain
    the same as the 4F.26A.4/4F.27 reference.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from task4f26a4_env import SCENE as VALIDATED_SCENE
    base = Path(VALIDATED_SCENE)
    tree = ET.parse(base)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("meshdir"):
        compiler.set("meshdir", os.path.relpath(
            (base.parent / compiler.get("meshdir")).resolve(), path.parent).replace("\\", "/"))
    world = root.find("worldbody")
    # Clone the exact existing ball body so mass/contact/friction remain
    # byte-for-byte inherited from the already validated physical scene.
    ball_template = world.find("body[@name='ball_0']")
    if ball_template is None:
        raise RuntimeError("pair scene is missing its validated ball template")
    for name in ("ball_0", "ball_1"):
        body = world.find(f"body[@name='{name}']")
        if body is not None:
            world.remove(body)
    # Turn each fixed/mocap bin into a fixed parent carrying one hinged floor.
    bins = []
    for arm, color in BIN_ORDER:
        body_name = pair.BIN_BODY[arm][color]
        body = world.find(f"body[@name='{body_name}']")
        if body is None:
            raise RuntimeError(f"missing bin body {body_name}")
        body.attrib.pop("mocap", None)
        floor = next((g for g in list(body) if g.tag == "geom" and "floor" in g.get("name", "")), None)
        if floor is None:
            raise RuntimeError(f"missing physical bin floor {body_name}")
        floor_name = floor.get("name")
        floor_size_values = _vec(floor.get("size", ".088 .088 .012"))
        # Original box floor overlaps the side-wall footprints. Leave clearance
        # for the hinged panel to rotate while retaining >3x ball diameter.
        floor_size_values[0] = min(float(floor_size_values[0]), .068)
        floor_size_values[1] = min(float(floor_size_values[1]), .068)
        floor_size = " ".join(f"{v:.5f}" for v in floor_size_values)
        floor_rgba = floor.get("rgba", ".2 .2 .2 1")
        floor_friction = floor.get("friction", ".8 .005 .0001")
        floor_solref = floor.get("solref", ".004 1")
        body.remove(floor)
        sign = -1 if arm == "arm_a" else 1
        hinge_y = -sign * .088
        # The outward wall is a hinged-door sweep path and becomes the chute
        # opening; the other three walls continue to retain sorted balls.
        outlet_suffix = "wall_yn" if sign < 0 else "wall_yp"
        outlet_wall = next((g for g in list(body) if g.tag == "geom" and
                            g.get("name", "").endswith(outlet_suffix)), None)
        if outlet_wall is None:
            raise RuntimeError(f"missing outward discharge wall for {body_name}")
        wall_name = outlet_wall.get("name")
        wall_pos = _vec(outlet_wall.get("pos", f"0 {sign*.082:.3f} .057"))
        wall_size = _vec(outlet_wall.get("size", ".076 .006 .045"))
        wall_size[2] = .007  # low retaining lip; the opened door drops below it
        wall_pos[2] = .057
        wall_rgba = outlet_wall.get("rgba", ".2 .2 .2 1")
        wall_friction = outlet_wall.get("friction", ".8 .005 .0001")
        wall_solref = outlet_wall.get("solref", ".004 1")
        body.remove(outlet_wall)
        ET.SubElement(body, "geom", name=wall_name, type="box",
                      pos=" ".join(f"{v:.5f}" for v in wall_pos),
                      size=" ".join(f"{v:.5f}" for v in wall_size), rgba=wall_rgba,
                      friction=wall_friction, solref=wall_solref)
        gate = ET.SubElement(body, "body", name=GATE_PREFIX + arm + "_" + color,
                             pos=f"0 {hinge_y:.3f} 0")
        ET.SubElement(gate, "joint", name=GATE_PREFIX + arm + "_" + color + "_joint",
                      type="hinge", axis="1 0 0", range="-1.35 1.35", damping=".8")
        center_y = sign * .088
        ET.SubElement(gate, "geom", name=floor_name, type="box",
                      pos=f"0 {center_y:.3f} .012", size=floor_size,
                      rgba=floor_rgba, friction=floor_friction, solref=floor_solref,
                      density="100")
        bins.append((arm, color, body, sign))
    table_geom=next((g for g in list(world) if g.tag=="geom" and g.get("name")=="worktable"),None)
    if table_geom is None: raise RuntimeError("validated scene is missing worktable")
    table_center=_vec(table_geom.get("pos","0 0 0")); table_half=_vec(table_geom.get("size","1 1 1"))
    table_top=float(table_center[2]+table_half[2])
    _cut_table_openings(world, bins)
    # Outfeed lanes run away from each arm and end in physically separated
    # shallow collection pockets on the floor.
    for arm, color, body, sign in bins:
        bpos = _vec(body.get("pos", "0 0 0"))
        x, y = float(bpos[0]), float(bpos[1])
        theta = -sign * .72
        half_length = .48
        # Red bins sit at the end of the table and need a lower, inward-shifted
        # chute entrance; blue/green use the nominal under-bin edge.
        entry_offset = .30 if color == "red" else half_length * math.cos(abs(theta))
        target_entry_top = table_top-(.055 if color == "red" else .015)
        center_y = y + sign * entry_offset
        center_z = target_entry_top - half_length * math.sin(abs(theta)) - .008 * math.cos(abs(theta))
        ramp_outer_top = center_z-half_length*math.sin(abs(theta))+.008*math.cos(abs(theta))
        collector_top=ramp_outer_top-.005
        ramp = ET.SubElement(world, "geom", name=f"outfeed_{arm}_{color}_ramp",
            type="box", pos=f"{x:.4f} {center_y:.4f} {center_z:.4f}", euler=f"{theta:.4f} 0 0",
            size=f".050 {half_length:.4f} .008", rgba=".27 .29 .32 1", friction=".8 .005 .0001",
            solref=".004 1")
        for side in (-1, 1):
            ET.SubElement(world, "geom", name=f"outfeed_{arm}_{color}_rail_{side}",
                type="box", pos=f"{x+side*.074:.4f} {center_y:.4f} {center_z+.010:.4f}",
                euler=f"{theta:.4f} 0 0", size=f".004 {half_length:.4f} .010",
                rgba=".15 .17 .19 1", friction=".8 .005 .0001", solref=".004 1")
        exit_y = y + sign * .76
        ET.SubElement(world, "geom", name=f"outfeed_{arm}_{color}_collector",
            type="box", pos=f"{x:.4f} {exit_y:.4f} {collector_top-.012:.4f}", size=".058 .055 .012",
            rgba=".18 .20 .22 1", friction=".8 .005 .0001", solref=".004 1")
        for side in (-1, 1):
            ET.SubElement(world, "geom", name=f"outfeed_{arm}_{color}_collector_rail_{side}",
                type="box", pos=f"{x+side*.060:.4f} {exit_y:.4f} {collector_top+.038:.4f}",
                size=".004 .055 .050", rgba=".15 .17 .19 1", friction=".8 .005 .0001")
        ET.SubElement(world, "geom", name=f"outfeed_{arm}_{color}_endstop",
            type="box", pos=f"{x:.4f} {exit_y+sign*.060:.4f} {collector_top+.068:.4f}",
            size=".058 .006 .080", rgba=".15 .17 .19 1", friction=".8 .005 .0001")
    # Fixed compiled ball pool. Offstage bodies are still in the model and are
    # initialized only when a free slot is assigned a new stream ticket.
    for i in range(pool_size):
        body = deepcopy(ball_template)
        body.set("name", f"ball_pool_{i:03d}")
        joint = body.find("freejoint")
        geom = body.find("geom")
        if joint is None or geom is None:
            raise RuntimeError("validated ball template requires freejoint and geom")
        joint.set("name", f"ball_pool_joint_{i:03d}")
        geom.set("name", f"ball_pool_geom_{i:03d}")
        body.set("pos", f"{3.+i*.10:.3f} 2 .022")
        world.append(body)
    actuators = root.find("actuator")
    if actuators is None:
        actuators = ET.SubElement(root, "actuator")
    for arm, color, *_ in bins:
        name = GATE_PREFIX + arm + "_" + color
        ET.SubElement(actuators, "position", name=name + "_act", joint=name + "_joint",
                      kp="120", kv="5", ctrlrange="-1.35 1.35")
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def inside_bin(sim, ball_id, arm, color):
    pos = sim.data.body(ball_id).xpos
    site = sim.data.site(pair.BIN_SITE[arm][color]).xpos
    in_bounds = abs(pos[0]-site[0]) < .054 and abs(pos[1]-site[1]) < .054 and .119 <= pos[2] <= .22
    bname = pair.BIN_BODY[arm][color]
    b_id = sim.model.body(bname).id
    descendants = {b_id}
    for bid in range(1, sim.model.nbody):
        parent = int(sim.model.body_parentid[bid])
        if parent in descendants:
            descendants.add(bid)
    floor_ids = {gid for gid in range(sim.model.ngeom)
                 if int(sim.model.geom_bodyid[gid]) in descendants and
                 "floor" in (sim.model.geom(gid).name or "")}
    geom_id = sim.model.geom("ball_pool_geom_" + ball_id[-3:]).id
    contact = any({int(sim.data.contact[i].geom1), int(sim.data.contact[i].geom2)}
                  == {geom_id, floor} for i in range(sim.data.ncon) for floor in floor_ids)
    speed = float(np.linalg.norm(dual._body_linear_velocity(sim, ball_id))) if hasattr(dual, "_body_linear_velocity") else 0.
    if not hasattr(dual, "_body_linear_velocity"):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(sim.model, sim.data, mujoco.mjtObj.mjOBJ_BODY,
                                 sim.model.body(ball_id).id, v, 0)
        speed = float(np.linalg.norm(v[3:]))
    return bool(in_bounds), bool(contact), speed


def ball_speed(sim, ball_id):
    v = np.zeros(6)
    mujoco.mj_objectVelocity(sim.model, sim.data, mujoco.mjtObj.mjOBJ_BODY,
                             sim.model.body(ball_id).id, v, 0)
    return float(np.linalg.norm(v[3:]))


def configure_gates(sim, hold_command=0.):
    """Counter the gravity bias measured for the hinged plate bodies."""
    for arm, color in BIN_ORDER:
        aid = sim.model.actuator(GATE_PREFIX + arm + "_" + color + "_act").id
        sim.data.ctrl[aid] = float(hold_command)


def verify_discharge(sim, ball_id, arm, color, speed_limit=.025):
    pos = sim.data.body(ball_id).xpos.copy()
    center = sim.data.site(pair.BIN_SITE[arm][color]).xpos.copy()
    sign = -1 if arm == "arm_a" else 1
    lane_progress = sign * (pos[1] - center[1])
    lane_x_ok = abs(pos[0] - center[0]) < .075
    lane_z_ok = -.67 < pos[2] < .10
    lane_y_ok = .50 < lane_progress < .90
    speed = ball_speed(sim, ball_id)
    outside = (abs(pos[0] - center[0]) < .055 and
               sign * (pos[1] - center[1]) > .37 and
               pos[2] < .10)
    lane = bool(lane_x_ok and lane_y_ok and lane_z_ok)
    return {"verified": bool(outside and lane and speed < speed_limit),
            "outside_bin": bool(outside), "on_outfeed": lane,
            "speed_m_s": speed, "position_xyz_m": pos.tolist()}


def _set_ball(sim, body_id, position, color):
    token = body_id[-3:]
    joint = sim.data.joint(f"ball_pool_joint_{token}")
    joint.qpos[:] = [*map(float, position), 1., 0., 0., 0.]
    joint.qvel[:] = 0.
    sim.model.geom(f"ball_pool_geom_{token}").rgba[:] = pair.RGBA[color]
    mujoco.mj_forward(sim.model, sim.data)


def drain_ticket(sim, body_id, ticket_id, arm, color, timeout_s=8.):
    """Release a verified sorted ball through its gate; leave it at outfeed."""
    inside, floor, speed = inside_bin(sim, body_id, arm, color)
    if not (inside and floor and speed < .025):
        raise RuntimeError(f"SORTED verification failed: inside={inside} floor={floor} speed={speed}")
    aid = sim.model.actuator(GATE_PREFIX + arm + "_" + color + "_act").id
    sign = -1 if arm == "arm_a" else 1
    hold = 0.
    sim.data.ctrl[aid] = hold - sign * 1.20
    start = float(sim.data.time)
    while sim.data.time - start < timeout_s:
        sim.step(1)
        status = verify_discharge(sim, body_id, arm, color)
        if status["verified"]:
            # A brief settling interval prevents unsafe collection of a moving body.
            settle_start = sim.data.time
            while sim.data.time - settle_start < .20:
                sim.step(1)
            status = verify_discharge(sim, body_id, arm, color)
            if status["verified"]:
                sim.data.ctrl[aid] = hold
                return {"ticket_id": ticket_id, "body_id": body_id,
                        "arm": arm, "color": color,
                        "sorted_time_s": start, "discharged_time_s": float(sim.data.time),
                        "drain_time_s": float(sim.data.time-start), **status}
        if sim._robot_contact_violations(sim.data):
            raise RuntimeError("robot contact safety fault during bin drain")
    sim.data.ctrl[aid] = hold
    final = verify_discharge(sim, body_id, arm, color)
    angle = float(sim.data.joint(GATE_PREFIX + arm + "_" + color + "_joint").qpos[0])
    position = sim.data.body(body_id).xpos.tolist()
    floor_name = sim.model.geom(f"{color}_box_floor" if arm == "arm_a" and color != "blue" else
                                "box_floor" if arm == "arm_a" else
                                pair.BIN_BODY[arm][color] + "_floor").name
    contacts = []
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        n1, n2 = sim.model.geom(int(c.geom1)).name, sim.model.geom(int(c.geom2)).name
        if n1 == floor_name or n2 == floor_name:
            contacts.append((n1, n2, float(c.dist)))
    raise TimeoutError(f"outfeed discharge timeout for {ticket_id}: angle={angle:.3f}, "
                       f"position={position}, final={final}, contacts={contacts[:8]}")


def validate_single_ticket(scene: Path, arm: str, color: str, seed: int = 27):
    """Drop one pool body into a target bin, then verify physical discharge."""
    sim = dual.DualArmSimulation(scene)
    configure_gates(sim)
    for _ in range(round(.5 / sim.dt)):
        sim.step(1)
    body_id = "ball_pool_000"
    site = sim.data.site(pair.BIN_SITE[arm][color]).xpos.copy()
    # Independent drain test begins with a settled, correctly sorted ball.
    # Placement dynamics are covered by the paired sorter regression.
    _set_ball(sim, body_id, [site[0], site[1], site[2]], color)
    for _ in range(round(.75 / sim.dt)):
        sim.step(1)
    inside, floor, speed = inside_bin(sim, body_id, arm, color)
    row = {"seed": seed, "arm": arm, "color": color, "ball_id": "ticket_000000000000",
           "entry_pose": "settled_bin_center", "sorted": bool(inside and floor and speed < .025),
           "sort_speed_m_s": speed}
    if not row["sorted"]:
        row.update(success=False, error="sorted verification failed", inside=inside, floor=floor)
        return row
    try:
        discharged = drain_ticket(sim, body_id, row["ball_id"], arm, color)
        row.update(success=True, **discharged)
    except Exception as exc:
        row.update(success=False, error=f"{type(exc).__name__}: {exc}")
    row["sim_end_s"] = float(sim.data.time)
    row["body_count"] = int(sim.model.nbody)
    row["geom_count"] = int(sim.model.ngeom)
    return row


def run_pair_with_concurrent_outfeed(sim, starts, identifiers, slots, tickets,
                                    rows_by_ticket, pool, lifecycle, policy, planner,
                                    drain_after_placement=False, frame_callback=None):
    """Run the validated pair controller while opening bins after arms return."""
    options=__import__("task4f26a4_env").rollout_options(starts,live_sim=sim,
        live_ball_ids=identifiers,live_drop_slots=slots,residual_policy=policy,
        clearance_planner=planner,interactive=True,frame_callback=frame_callback)
    episode=pair.pair_episode_steps(**options)
    draining={}; drained={}
    def finish(ticket, rec, active, discharge, now):
        elapsed=now-active["started_s"]
        pool.verify_discharge(rec["body_id"],ticket.ball_id,
            outside_bin=discharge["outside_bin"],on_outfeed=discharge["on_outfeed"],
            speed_m_s=discharge["speed_m_s"])
        lifecycle.transition(ticket.ball_id,"DISCHARGED",now,
            discharge_time_s=elapsed,outfeed_xyz=discharge["position_xyz_m"])
        pool.release(rec["body_id"],ticket.ball_id)
        sim.data.ctrl[active["actuator"]]=0.
        _set_ball(sim,rec["body_id"],[3.+int(rec["body_id"][-3:])*.10,2.,-.698],ticket.color)
        drained[ticket.ball_id]={**discharge,"drain_time_s":elapsed,
            "discharged_s":now,"sorted_s":active["started_s"]}
    try:
        frame=next(episode)
        while True:
            world,states=frame
            now=float(world.data.time)
            for ticket in tickets:
                rec=rows_by_ticket[ticket.ball_id]; arm=rec["arm"]
                if ticket.ball_id in drained: continue
                state=states[arm]
                safe_to_drain=(state.get("ready") and state.get("sorted")) or (
                    int(state.get("phase",0))>=4 and
                    (drain_after_placement or int(state.get("return_stage",0))>=1))
                if ticket.ball_id not in draining and safe_to_drain:
                    body_id=rec["body_id"]
                    inside,floor,speed=inside_bin(world,body_id,arm,ticket.color)
                    if not (inside and floor and speed<.025):
                        raise RuntimeError(f"SORTED verification failed before outfeed: {ticket.ball_id}")
                    lifecycle.transition(ticket.ball_id,"SORTED",now,owner=arm,bin=ticket.color)
                    sign=-1 if arm=="arm_a" else 1
                    aid=world.model.actuator(GATE_PREFIX+arm+"_"+ticket.color+"_act").id
                    world.data.ctrl[aid]=-sign*1.20
                    draining[ticket.ball_id]={"started_s":now,"stable_since":None,"actuator":aid}
                active=draining.get(ticket.ball_id)
                if active:
                    discharge=verify_discharge(world,rec["body_id"],arm,ticket.color)
                    if discharge["verified"]:
                        if active["stable_since"] is None: active["stable_since"]=now
                        elif now-active["stable_since"] >= .20:
                            finish(ticket,rec,active,discharge,now)
                    else:
                        active["stable_since"]=None
            try:
                frame=episode.send({})
            except StopIteration as end:
                result=end.value
                # The final controller state can become ready immediately
                # before generator termination. Start any remaining gates,
                # then advance only the physics until each outfeed settles.
                now=float(sim.data.time)
                for ticket in tickets:
                    if ticket.ball_id in drained: continue
                    rec=rows_by_ticket[ticket.ball_id]; arm=rec["arm"]
                    if ticket.ball_id not in draining:
                        inside,floor,speed=inside_bin(sim,rec["body_id"],arm,ticket.color)
                        if not (inside and floor and speed<.025):
                            raise RuntimeError(f"final SORTED verification failed before outfeed: {ticket.ball_id}")
                        lifecycle.transition(ticket.ball_id,"SORTED",now,owner=arm,bin=ticket.color)
                        sign=-1 if arm=="arm_a" else 1
                        aid=sim.model.actuator(GATE_PREFIX+arm+"_"+ticket.color+"_act").id
                        sim.data.ctrl[aid]=-sign*1.20
                        draining[ticket.ball_id]={"started_s":now,"stable_since":None,"actuator":aid}
                timeout_start=float(sim.data.time)
                while len(drained)<len(tickets) and sim.data.time-timeout_start<8.:
                    sim.step(1)
                    now=float(sim.data.time)
                    for ticket in tickets:
                        if ticket.ball_id in drained: continue
                        rec=rows_by_ticket[ticket.ball_id]; active=draining[ticket.ball_id]
                        discharge=verify_discharge(sim,rec["body_id"],rec["arm"],ticket.color)
                        if discharge["verified"]:
                            if active["stable_since"] is None: active["stable_since"]=now
                            elif now-active["stable_since"]>=.20:
                                finish(ticket,rec,active,discharge,now)
                        else: active["stable_since"]=None
                    if sim._robot_contact_violations(sim.data):
                        raise RuntimeError("robot contact safety fault during concurrent outfeed")
                if len(drained)!=len(tickets):
                    pending={t.ball_id:{"q":float(sim.data.joint(GATE_PREFIX+rows_by_ticket[t.ball_id]["arm"]+"_"+t.color+"_joint").qpos[0]),
                        "position":sim.data.body(rows_by_ticket[t.ball_id]["body_id"]).xpos.tolist(),
                        "check":verify_discharge(sim,rows_by_ticket[t.ball_id]["body_id"],rows_by_ticket[t.ball_id]["arm"],t.color)}
                        for t in tickets if t.ball_id not in drained}
                    raise RuntimeError(f"DISCHARGED verification timed out after pair run: {pending}")
                return result,drained
    finally:
        episode.close()


def validate_all_bins(pool_size=8):
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        scene = build_outfeed_scene(Path(td) / "outfeed.xml", pool_size)
        # Fail early on malformed actuator/joint/geometry construction.
        m = mujoco.MjModel.from_xml_path(str(scene))
        assert m.nbody >= pool_size + 1 and m.ngeom > 100
        for i, (arm, color) in enumerate(BIN_ORDER):
            row = validate_single_ticket(scene, arm, color, seed=27000+i)
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in results for k in r))
    with (out / "outfeed_validation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(results)
    config = {"scene": "separate 4F.27B gravity-door scene based on verified 4F.25D", "bins": 6,
              "pool_size": pool_size, "gate_angle_rad": 1.20,
              "chute_slope_rad": .72, "settle_speed_limit_m_s": .025,
              "original_ball_physics_changed": False}
    (out / "outfeed_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return results


def run_integrated(count=20, pool_size=8, seed=42727027, *,
                   drain_after_placement=False, run_id="", stop_event=None,
                   progress_callback=None, frame_callback=None):
    """Finite acceptance harness using the real sorter, drain and body pool.

    The operational source is infinite; ``count`` here is only the external
    validation stop limit. The MuJoCo model and its body count stay fixed.
    """
    from dataclasses import replace
    from task4f26a4_env import rollout_options
    import task4f26a5_feed as feeder_ref
    import task4f27_probe as return_probe

    if count is None and stop_event is None:
        raise ValueError("unbounded operation requires an external stop_event")
    OUT.mkdir(parents=True, exist_ok=True)
    sim = dual.DualArmSimulation(build_outfeed_scene(OUT / "scene_4f27b_outfeed.xml", pool_size))
    configure_gates(sim)
    pool = ReusableBodyPool([f"ball_pool_{i:03d}" for i in range(pool_size)])
    source = InfiniteTicketSource(interval_s=.75, seed=seed, max_pending=64)
    life_rows=[]; sort_rows=[]; recovery_rows=[]; util_rows=[]; safety_rows=[]; memory_rows=[]
    life_path=OUT/(f"ball_lifecycle_log_{run_id}.csv" if run_id else "ball_lifecycle_log.csv")
    life_fp=life_path.open("w",newline="",encoding="utf-8-sig")
    life_writer=csv.DictWriter(life_fp,fieldnames=("time_s","ticket_id","slot","from","status","details_json"))
    life_writer.writeheader()
    def stream_lifecycle(event):
        base={k:event.get(k) for k in ("time_s","ticket_id","slot","from","status")}
        base["details_json"]=json.dumps({k:v for k,v in event.items() if k not in base},ensure_ascii=False,default=str)
        life_writer.writerow(base); life_fp.flush()
    lifecycle=BoundedLifecycle(max_active=pool_size,event_sink=stream_lifecycle,recent_events=256)
    tracing = False
    import psutil
    process_memory = psutil.Process()
    rss_baseline_bytes = process_memory.memory_info().rss
    tracemalloc.start(); tracing=True
    memory_baseline_bytes=tracemalloc.get_traced_memory()[0]
    cpu0=time.process_time(); wall0=time.perf_counter(); start_sim=float(sim.data.time)
    original_inside=pair._inside_target
    def checked_inside(world, body_id, arm, color):
        return inside_bin(world, body_id, arm, color)
    pair._inside_target=checked_inside
    try:
        completed=0; pair_count=0; max_queue=0
        active_seconds={a:0. for a in ARMS}; last_completion={a:None for a in ARMS}
        while count is None or completed < count:
            if count is None and stop_event.is_set():
                for a, c in BIN_ORDER:
                    sim.data.ctrl[sim.model.actuator(GATE_PREFIX+a+"_"+c+"_act").id] = 0.
                stop_started = float(sim.data.time)
                while any(abs(float(sim.data.joint(GATE_PREFIX+a+"_"+c+"_joint").qpos[0])) > .025
                          for a, c in BIN_ORDER):
                    sim.step(1)
                    if sim.data.time-stop_started > 2.:
                        raise RuntimeError("external stop could not close outfeed gates")
                    if any(a["violation"] or a["governor"].violation for a in sim.arms.values()):
                        raise RuntimeError("safety fault during external-stop gate closure")
                break
            # Interlock the inlet against a recently opened target floor. Close
            # gates on demand and wait only for the measured joint position.
            for arm,color in BIN_ORDER:
                aid=sim.model.actuator(GATE_PREFIX+arm+"_"+color+"_act").id
                sim.data.ctrl[aid]=0.
            close_start=float(sim.data.time)
            while any(abs(float(sim.data.joint(GATE_PREFIX+a+"_"+c+"_joint").qpos[0]))>.025
                      for a,c in BIN_ORDER):
                sim.step(1)
                if sim.data.time-close_start>2.0:
                    raise RuntimeError("outfeed gate failed to close; inlet interlock stopped feed")
                if any(a["violation"] or a["governor"].violation for a in sim.arms.values()):
                    raise RuntimeError("robot safety fault while closing outfeed gates")
            tickets=[]
            while len(tickets)<2 and (count is None or completed+len(tickets)<count):
                free=min(2,pool.free_count)
                due=source.admit(float(sim.data.time),physical_slots_free=free,system_available=True)
                max_queue=max(max_queue,len(source.pending))
                tickets.extend(due[:2-len(tickets)])
                if len(tickets)>=2 or (count is not None and completed+len(tickets)>=count):break
                next_s=source.next_time
                if not math.isfinite(next_s):break
                while sim.data.time+1e-9<next_s:
                    if count is None and stop_event.is_set():
                        break
                    sim.step(1)
                    if any(a["violation"] or a["governor"].violation for a in sim.arms.values()):
                        raise RuntimeError("robot safety fault while waiting for the next feed ticket")
            if not tickets:
                if count is None and stop_event.is_set():
                    break
                raise RuntimeError("infinite source could not provide the next ticket")
            if count is not None:
                tickets=tickets[:count-completed]
            starts=[]; identifiers={}; slots={}; rows_by_ticket={}
            admitted_s=float(sim.data.time)
            for j,ticket in enumerate(tickets):
                arm=ARMS[ticket.sequence%2]
                body_id=pool.acquire(ticket.ball_id)
                if body_id is None: raise RuntimeError("backpressure admitted without a free physical body")
                lifecycle_ticket=StreamTicket(ticket.sequence,ticket.ball_id,ticket.color,
                    ticket.arrival_time_s,ticket.position_xyz_m)
                lifecycle.add(lifecycle_ticket,int(body_id[-3:]),admitted_s)
                lifecycle.transition(ticket.ball_id,"RESERVED",admitted_s,owner=arm,body_id=body_id)
                lifecycle.transition(ticket.ball_id,"PICKING",admitted_s)
                if arm=="arm_a": position=np.asarray(ticket.position_xyz_m,float)
                else: position=feeder_ref.incoming_position(sim,arm,ticket)
                case=feeder_ref.case("stationary",500+ticket.sequence,arm,ticket.color,0.)
                start=replace(case,position=tuple(position))
                starts.append(start); identifiers[arm]=body_id
                slots[arm]=(0.,0.)
                _set_ball(sim,body_id,position,ticket.color)
                rows_by_ticket[ticket.ball_id]={"ticket":ticket,"body_id":body_id,"arm":arm,
                    "color":ticket.color,"scheduled_s":ticket.arrival_time_s,"feed_s":admitted_s}
            if len(set(identifiers)) != len(tickets): raise RuntimeError("two tickets assigned to the same arm")
            for arm,body_id in identifiers.items():
                if pair._arm_has_contact(sim,arm) if hasattr(pair,"_arm_has_contact") else False:
                    raise RuntimeError(f"{arm} contact before assignment")
            result,drained=run_pair_with_concurrent_outfeed(sim,starts,identifiers,slots,
                tickets,rows_by_ticket,pool,lifecycle,feeder_ref.policy(feeder_ref.START),
                return_probe.planner,drain_after_placement=drain_after_placement,
                frame_callback=frame_callback)
            pair_count+=1; end_s=float(sim.data.time)
            any_safety=bool(result["safety_events"] or result["collision_events"] or result["predicted_path_stop"])
            for ticket in tickets:
                rec=rows_by_ticket[ticket.ball_id]; arm=rec["arm"]; body_id=rec["body_id"]
                arm_result=result["arms"][arm]
                rec.update(run_id=run_id,success=bool(arm_result["success"]),failure=arm_result["failure"],
                           sorted_time_s=drained.get(ticket.ball_id,{}).get("sorted_s"),
                           sort_cycle_s=end_s-admitted_s,
                           arm_cycle_s=(arm_result.get("phase_times_s") or {}).get("cycle"),
                           arm_return_s=(arm_result.get("phase_times_s") or {}).get("return_ready"),
                           feed_queue_wait_s=max(0.,admitted_s-ticket.arrival_time_s),
                           safety_events=int(any_safety), reset_count=0)
                if not arm_result["success"] or any_safety:
                    if ticket.ball_id in lifecycle.active:
                        lifecycle.transition(ticket.ball_id,"FAILED",end_s,reason=arm_result["failure"] or "safety")
                    sort_rows.append(rec)
                    detail={"failure":arm_result["failure"],"predicted_path_stop":result["predicted_path_stop"],
                            "safety_events":result["safety_events"],"collision_events":result["collision_events"],
                            "arm_events":[e for e in result["events"] if e.get("arm_id")==arm]}
                    raise RuntimeError(f"sort/safety failure for {ticket.ball_id}: "
                                       f"{json.dumps(detail,ensure_ascii=False,default=str)}")
                rec["sorted_verified"]=True
                active_seconds[arm]+=end_s-admitted_s
                recovery_events=[e for e in result["events"] if e.get("event") in (
                    "adaptive_return_waypoint_selected","ik_recovered")]
                recovery_rows.extend([dict(ticket_id=ticket.ball_id,**e) for e in recovery_events])
                rec["return_fallbacks"]=sum(e.get("event")=="adaptive_return_waypoint_selected" for e in recovery_events)
            for ticket in tickets:
                rec=rows_by_ticket[ticket.ball_id]; arm=rec["arm"]; body_id=rec["body_id"]
                discharged=drained.get(ticket.ball_id)
                if not discharged:
                    if ticket.ball_id in lifecycle.active:
                        lifecycle.transition(ticket.ball_id,"FAILED",float(sim.data.time),reason="outfeed_not_discharged")
                    raise RuntimeError(f"DISCHARGED verification failed for {ticket.ball_id}")
                previous_uses=sum(1 for r in sort_rows if r["body_id"]==body_id)
                rec.update(discharged_s=discharged["discharged_s"],drain_time_s=discharged["drain_time_s"],
                           discharged_verified=True,discharge_position=discharged["position_xyz_m"],
                           pool_reused_before=(previous_uses>0),
                           body_reuse_count_before_this_ticket=previous_uses)
                sort_rows.append(rec); completed+=1
                last_completion[arm]=float(discharged["discharged_s"])
            mem_now,mem_peak=tracemalloc.get_traced_memory()
            memory_rows.append(dict(ticket_count=completed,sim_time_s=float(sim.data.time),
                python_current_bytes=mem_now,python_peak_bytes=mem_peak,
                python_baseline_bytes=memory_baseline_bytes,
                rss_baseline_bytes=rss_baseline_bytes,
                rss_bytes=process_memory.memory_info().rss,
                body_count=int(sim.model.nbody),geom_count=int(sim.model.ngeom),
                active_pool_bodies=len(pool.owned),pending_queue=len(source.pending)))
            util_rows.append(dict(ticket_count=completed,sim_time_s=float(sim.data.time),
                arm_a_utilization=active_seconds["arm_a"]/max(1e-9,sim.data.time-start_sim),
                arm_b_utilization=active_seconds["arm_b"]/max(1e-9,sim.data.time-start_sim),
                arm_a_last_completion_s=last_completion["arm_a"],arm_b_last_completion_s=last_completion["arm_b"]))
            safety_rows.append(dict(ticket_count=completed,sim_time_s=float(sim.data.time),
                safety_event=0,collision_event=0,predicted_path_stop=0,reset_count=0))
            print(json.dumps({"integrated_validation_count":count,"completed":completed,
                "sim_time_s":float(sim.data.time-start_sim),"body_count":int(sim.model.nbody),
                "free_bodies":pool.free_count,"active_bodies":len(pool.owned),
                "pending_queue":len(source.pending)},ensure_ascii=False),flush=True)
            if progress_callback is not None:
                progress_callback(completed, {"sim_time_s":float(sim.data.time-start_sim),
                    "pair_waves":pair_count,"pool_free":pool.free_count})
        return {"requested":count,"completed":completed,"external_stop":bool(count is None and stop_event.is_set()),
            "sorted":sum(bool(r.get("sorted_verified")) for r in sort_rows),
            "discharged":sum(bool(r.get("discharged_verified")) for r in sort_rows),
            "success_rate":sum(bool(r.get("discharged_verified")) for r in sort_rows)/max(1,completed),
            "sim_time_s":float(sim.data.time-start_sim),"throughput_balls_min":60*completed/max(1e-9,sim.data.time-start_sim),
            "mean_drain_s":float(np.mean([r["drain_time_s"] for r in sort_rows])) if sort_rows else None,
            "max_drain_s":max([r["drain_time_s"] for r in sort_rows],default=None),
            "body_count":int(sim.model.nbody),"geom_count":int(sim.model.ngeom),
            "pool_size":pool_size,"pool_reuses":max(0,completed-pool_size),
            "pending_queue_max":max_queue,"resets":0,
            "safety_event_count":sum(r["safety_events"] for r in sort_rows),
            "cpu_s":time.process_time()-cpu0,"wall_s":time.perf_counter()-wall0,
            "pair_waves":pair_count,"lifecycle_active_at_end":len(lifecycle.active),
            "lifecycle_high_water":lifecycle.high_water,
            "source_total_created":source.sequence,"source_pending_at_end":len(source.pending),
            "pool_high_water":pool.high_water,"python_peak_bytes":tracemalloc.get_traced_memory()[1],
            "python_baseline_bytes":memory_baseline_bytes,
            "python_end_bytes":tracemalloc.get_traced_memory()[0],
            "rss_baseline_bytes":rss_baseline_bytes,
            "rss_end_bytes":process_memory.memory_info().rss,
            "all_rows":sort_rows,"lifecycle_rows":life_rows,"recovery_rows":recovery_rows,
            "memory_rows":memory_rows,"utilization_rows":util_rows,"safety_rows":safety_rows}
    finally:
        pair._inside_target=original_inside
        life_fp.close()
        if tracing: tracemalloc.stop()


def save_integrated(run, count):
    OUT.mkdir(parents=True,exist_ok=True)
    summary={k:v for k,v in run.items() if not k.endswith("_rows")}
    (OUT/f"integrated_{count}_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    mapping={"all_rows":"continuous_sorting_results.csv",
        "recovery_rows":"recovery_events.csv","memory_rows":"memory_usage.csv",
        "utilization_rows":"arm_utilization.csv","safety_rows":"safety_events.csv"}
    for key,name in mapping.items():
        rows=run[key]
        if not rows: continue
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (OUT/name).open("a",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            if f.tell()==0:w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=int, default=8)
    args = parser.parse_args()
    validate_all_bins(args.pool)

"""Replay a 4F.26A.5 clearance failure and expose the unchanged guard evidence."""
import json
import sys

import mujoco
import numpy as np

import task4f26a5_feed as feed
import task4f24b as dual


def planner(sim, arm, ball_id, color, grip, default_offset, stage):
    base, _ = feed.pair._base_frame(sim, arm)
    box = sim.data.site(feed.pair.BIN_SITE[arm][color]).xpos
    outward = box[:2] - base[:2]
    outward = outward / max(np.linalg.norm(outward), 1e-9)
    side = np.array([-outward[1], outward[0]])
    candidates = [np.asarray(default_offset, float),
                  np.array([0., 0., .12]), np.array([0., 0., .10]),
                  np.array([0., 0., .08]), np.array([0., 0., .06]),
                  np.array([outward[0]*.06, outward[1]*.06, .08]),
                  np.array([outward[0]*.10, outward[1]*.10, .08]),
                  np.array([side[0]*.07, side[1]*.07, .08]),
                  np.array([-side[0]*.07, -side[1]*.07, .08])]
    qadr = sim.arms[arm]["qadr"]
    attempts = []
    last = None
    for offset in candidates:
        xyz = grip + offset
        q, ik = sim.inverse_kinematics(arm, xyz)
        if not ik["reachable"]:
            last = {"safe": False, "reason": "clearance_waypoint_ik_unreachable",
                    "samples": 0, "collisions": []}
            attempts.append({"offset": offset.tolist(), "ik": ik, "path": last})
            continue
        path = (sim.check_joint_path(arm, q, permitted_balls=set(), permitted_bins=set(),
                                     permitted_surfaces=set()) if stage == "early_withdraw"
                else sim.check_joint_path(arm, q))
        if not path["safe"]:
            attempts.append({"offset": offset.tolist(), "ik": ik, "path": path})
            last = path
            continue
        before = sim.data.qpos[qadr].copy()
        try:
            sim.data.qpos[qadr] = q
            mujoco.mj_forward(sim.model, sim.data)
            home = sim.check_joint_path(arm, dual.HOME)
        finally:
            sim.data.qpos[qadr] = before
            mujoco.mj_forward(sim.model, sim.data)
        attempts.append({"offset": offset.tolist(), "ik": ik, "path": path, "home": home})
        if home["safe"]:
            return {"q": q.copy(), "xyz": xyz.copy(), "ik": ik, "path": path,
                    "fallback": not np.allclose(offset, default_offset), "attempts": attempts}
        last = home
    return {"q": np.zeros(7), "xyz": grip + candidates[-1],
            "ik": {"reachable": False, "reason": "no_safe_clearance_trajectory"},
            "path": {"safe": False, "reason": "no_safe_clearance_trajectory",
                     "samples": 0, "collisions": [], "last_failure": last},
            "fallback": True, "attempts": attempts}


def main(seed=4284100):
    original = feed.pair.run_pair_episode

    def capture(*args, **kwargs):
        kwargs["clearance_planner"] = planner
        result = original(*args, **kwargs)
        failures = [e for e in result["events"] if e.get("event") == "return_path_rejected"]
        if failures:
            sim = kwargs["live_sim"]
            print("RETURN_FAILURE", json.dumps(failures, ensure_ascii=False), flush=True)
            arm = failures[0]["arm_id"]
            print("ARM_QPOS", sim.joint_positions(arm).tolist(), flush=True)
            for index in range(20):
                body_name = f"ball_{index:04d}"
                print("BALL", body_name, sim.data.body(body_name).xpos.tolist(), flush=True)
            print("CURRENT_CONTACTS", sim._robot_contact_violations(sim.data), flush=True)
        return result

    feed.pair.run_pair_episode = capture
    try:
        run = feed.simulate(20, seed, .75, waves=True, slots=True)
        print("METRICS", json.dumps(run[1], ensure_ascii=False), flush=True)
    finally:
        feed.pair.run_pair_episode = original


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4284100)

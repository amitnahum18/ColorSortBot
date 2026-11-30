"""Reproducibility and physics guardrails, independent of video rendering."""
import hashlib, json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco
from colorsortbot import Environment, ROOT

def main():
    env=Environment(); source=mujoco.MjModel.from_xml_path(str(ROOT/'vendor/franka_emika_panda/panda.xml'))
    for i in range(1,8):
        np.testing.assert_array_equal(env.model.joint(f'joint{i}').range,source.joint(f'joint{i}').range)
    for i in range(1,9):
        for field in ('gainprm','biasprm','forcerange','ctrlrange'):
            np.testing.assert_array_equal(getattr(env.model.actuator(f'actuator{i}'),field),getattr(source.actuator(f'actuator{i}'),field))
    robot_source=ET.parse(ROOT/'vendor/franka_emika_panda/panda.xml').getroot().find('worldbody/body')
    robot_scene=ET.parse(ROOT/'scene.xml').getroot().find('worldbody/body')
    # Only an invisible coordinate site was added to the official robot tree.
    grip=robot_scene.find(".//site[@name='grip']")
    robot_scene.find(".//body[@name='hand']").remove(grip)
    def canonical(e): return (e.tag,tuple(sorted(e.attrib.items())),tuple(canonical(c) for c in e))
    assert canonical(robot_source)==canonical(robot_scene)
    assert env.model.nu==8 and env.model.neq==1
    assert env.model.eq_type[0]==mujoco.mjtEq.mjEQ_JOINT
    assert env.model.body('ball_0').mocapid[0]==-1
    assert env.model.joint('ball_joint_0').type[0]==mujoco.mjtJoint.mjJNT_FREE
    assert env.model.geom('ball_geom_0').contype[0]!=0
    obs=env.observations()
    assert obs['balls']['state'].shape==(8,14)
    assert obs['robot']['arms'].shape==(3,40)
    assert obs['track']['cells'].shape==(2,16,12)
    assert obs['bins']['state'].shape==(8,15)
    assert np.all(obs['balls']['valid_mask'][1:]==0)
    assert not np.shares_memory(obs['robot']['arms'],env.data.qpos)
    # A diagnostic control condition, separate from ALL task trials.
    env.model.opt.gravity[:]=0; mujoco.mj_forward(env.model,env.data)
    p=env.ball.copy(); env.hold(3.)
    no_gravity_displacement=float(np.linalg.norm(env.ball-p)); assert no_gravity_displacement<1e-6
    files=[ROOT/'colorsortbot.py',ROOT/'recording.py',ROOT/'scene.xml',ROOT/'vendor/franka_emika_panda/panda.xml']
    report={'official_robot_tree_unchanged_except_site':True,'seven_joint_ranges_unchanged':True,
        'eight_actuator_limits_and_gains_unchanged':True,'only_equality_is_original_finger_coupling':True,
        'ball_free_joint_and_collisions_enabled':True,'fixed_observation_shapes_pass':True,
        'separate_zero_gravity_control_displacement_m':no_gravity_displacement,
        'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    (out/'integrity.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=='__main__': main()

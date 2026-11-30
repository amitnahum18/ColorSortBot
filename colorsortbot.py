"""ColorSortBot: official Panda, motor-only control and physical sphere grasp."""
from __future__ import annotations
import argparse, csv, json, time
from contextlib import nullcontext
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
RADIUS = .022
BIN = np.array([.42, -.43, .03])
HOME = np.array([0., -.45, 0., -2.15, 0., 1.7, .7854])
ORIENTATION = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
COLORS = {'blue': 0, 'green': 1, 'purple': 2}

def vec(a): return ' '.join(str(float(v)) for v in a)

def build_scene():
    root = ET.parse(ROOT/'vendor/franka_emika_panda/panda.xml').getroot()
    root.set('model', 'ColorSortBot')
    root.find('compiler').set('meshdir', 'vendor/franka_emika_panda/assets')
    root.remove(root.find('keyframe'))  # Source key has no free-ball coordinates.
    opt = root.find('option')
    opt.set('timestep', '.001'); opt.set('iterations', '80'); opt.set('cone','elliptic')
    vis = ET.SubElement(root,'visual')
    ET.SubElement(vis,'global',offwidth='1280',offheight='720')
    ET.SubElement(vis,'quality',shadowsize='2048')
    ET.SubElement(vis,'headlight',diffuse='.7 .7 .7',ambient='.35 .35 .35')
    ET.SubElement(root.find(".//body[@name='hand']"),'site',name='grip',pos='0 0 .1029',size='.004',rgba='0 1 0 0',group='4')
    world = root.find('worldbody')
    ET.SubElement(world,'light',pos='0 -1 2',dir='0 0 -1',diffuse='.8 .8 .8')
    ET.SubElement(world,'geom',name='table',type='box',pos='.25 0 -.04',size='.85 .8 .04',rgba='.27 .31 .36 1')
    ET.SubElement(world,'geom',name='ground',type='plane',pos='0 0 -.72',size='3 3 .1',rgba='.14 .17 .21 1')
    for x in [-.5,1.]:
        for y in [-.65,.65]:
            ET.SubElement(world,'geom',type='box',pos=vec([x,y,-.39]),size='.035 .035 .35',rgba='.15 .18 .22 1')
    ramp = ET.SubElement(world,'body',name='ramp',pos='.48 .16 .108',euler='.06 0 0')
    ET.SubElement(ramp,'geom',name='ramp_floor',type='box',size='.075 .35 .012',rgba='.7 .73 .78 1',friction='.65 .001 .0001')
    for x in [-.08,.08]:
        ET.SubElement(ramp,'geom',name='rail_left' if x<0 else 'rail_right',type='box',pos=vec([x,0,.025]),size='.005 .35 .025',rgba='.38 .43 .5 1')
    ET.SubElement(ramp,'geom',name='stop',type='box',pos='0 -.35 .032',size='.08 .012 .032',rgba='.95 .57 .15 1',solref='.008 1')
    ET.SubElement(ramp,'geom',name='entry_stop',type='box',pos='0 .35 .025',size='.08 .008 .025',rgba='.38 .43 .5 1')
    # Colored strip is a flush visual marker; the actual floor remains collidable.
    ET.SubElement(ramp,'geom',type='box',pos='0 -.29 .0121',size='.074 .045 .0001',rgba='.9 .65 .2 1',contype='0',conaffinity='0')
    basket=ET.SubElement(world,'body',name='blue_bin',pos=vec(BIN))
    ET.SubElement(basket,'site',name='bin_target',pos='0 0 .02',size='.005',rgba='0 0 1 0',group='4')
    ET.SubElement(basket,'geom',name='bin_floor',type='box',size='.105 .105 .012',rgba='.05 .2 .85 1')
    for axis in [0,1]:
        for sign in [-1,1]:
            p=[0,0,.048]; p[axis]=sign*.111
            sz=[.117,.117,.06]; sz[axis]=.012
            ET.SubElement(basket,'geom',name=f'bin_wall_{axis}_{sign}',type='box',pos=vec(p),size=vec(sz),rgba='.06 .25 .9 .85')
    ball=ET.SubElement(world,'body',name='ball_0',pos='.48 .43 .16')
    ET.SubElement(ball,'freejoint',name='ball_joint_0')
    ET.SubElement(ball,'geom',name='ball_geom_0',type='sphere',size=str(RADIUS),mass='.025',rgba='.05 .4 1 1',friction='1 .005 .0001',condim='6')
    # Stiffer environment contacts reduce impact penetration without editing the robot.
    for geom in world.findall('geom') + ramp.findall('geom') + basket.findall('geom') + ball.findall('geom'):
        if geom.get('solref') is None: geom.set('solref','.004 1')
    path=ROOT/'scene.xml'; ET.indent(root); ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
    return path

class Environment:
    def __init__(self, dx=0., dy=0.):
        self.model=mujoco.MjModel.from_xml_path(str(build_scene()))
        self.data=mujoco.MjData(self.model)
        self.ik_data=mujoco.MjData(self.model)
        self.joints=[f'joint{i}' for i in range(1,8)]
        self.qadr=np.array([self.model.joint(n).qposadr[0] for n in self.joints])
        self.vadr=np.array([self.model.joint(n).dofadr[0] for n in self.joints])
        self.limits=np.array([self.model.joint(n).range for n in self.joints])
        self.gains=np.array([self.model.actuator(f'actuator{i}').gainprm[0] for i in range(1,8)])
        self.actuator_ids=np.array([self.model.actuator(f'actuator{i}').id for i in range(1,9)],dtype=int)
        # These eight official actuators each own one control slot in model order.
        self.ctrl_adr=self.actuator_ids.copy()
        self.force_limits=np.array([max(abs(self.model.actuator(f'actuator{i}').forcerange)) for i in range(1,9)])
        self.ball_geom_id=self.model.geom('ball_geom_0').id
        self.geom_body_names={self.model.geom(i).id:self.model.body(int(self.model.geom(i).bodyid[0])).name for i in range(self.model.ngeom)}
        # Reset initialization is the ONLY place the simulated ball state is written.
        self.data.qpos[self.qadr]=HOME
        self.data.joint('finger_joint1').qpos[0]=.04
        self.data.joint('finger_joint2').qpos[0]=.04
        y=.43+dy; z=.108+np.tan(.06)*(y-.16)+.012/np.cos(.06)+RADIUS+.001
        self.data.joint('ball_joint_0').qpos[:]=[.48+dx,y,z,1,0,0,0]
        mujoco.mj_forward(self.model,self.data)
        self.initial_ball=self.ball.copy(); self.target=HOME.copy(); self.opening=255.
        self.physics_lock=nullcontext
        self.fast_mode=False
        self.state='wait'; self.records=[]; self.hook=None; self.max_violation=0.; self.max_force_excess=0.
        self.max_bilateral_run=0.; self.bilateral_run=0.; self.min_distance=1e9; self.max_penetration=0.
        self.max_penetration_pair=None; self.bad_robot_contacts=set(); self.max_speed=0.; self.max_spin=0.; self.max_ball_z=0.
        self._last_record=-1.
    @property
    def ball(self): return self.data.body('ball_0').xpos.copy()
    @property
    def grip(self): return self.data.site('grip').xpos.copy()
    def observations(self, target_mask=None, balls=None, bins=None, arm_id=0, other_arms=None, include_diagnostics=False):
        """Fixed-shape, numeric, simulator-derived schema; optional scene registries enable fixtures."""
        target_mask=np.asarray(target_mask if target_mask is not None else [1,1,0],dtype=np.float64)
        if target_mask.shape!=(3,): raise ValueError('target_mask must have one entry per color')
        balls=balls or [{'id':0,'body':'ball_0','geom':'ball_geom_0','color':0}]
        bins=bins or [{'id':0,'site':'bin_target','pos':BIN,'size':np.array([.105,.105,.06]),'color_mask':np.array([1,0,0]),'count':0}]
        ball_array=np.zeros((8,14)); ball_array[:,1]=-1
        ball_props=np.zeros((8,2)); ball_valid=np.zeros(8); ball_target=np.zeros(8)
        track=np.zeros((2,16,12)); track_mask=np.zeros((2,16),dtype=np.int8)
        track_color=np.zeros((2,16,3),dtype=np.int8); track_nearest=np.ones((2,16))*2
        for slot,item in enumerate(balls[:8]):
            if item is None: continue
            body=item['body']; geom=item['geom']; color=int(item['color'])
            bid=self.model.body(body).id
            velocity=np.zeros(6); mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,bid,velocity,0)
            pos=self.data.body(body).xpos.copy(); lin=velocity[3:]; ang=velocity[:3]
            radius=float(self.model.geom(geom).size[0]); mass=float(self.model.body(body).mass[0])
            hits=[]
            for c in self.data.contact:
                if self.model.geom(int(c.geom1)).name==geom or self.model.geom(int(c.geom2)).name==geom:
                    other=int(c.geom2 if self.model.geom(int(c.geom1)).name==geom else c.geom1)
                    hits.append(self.model.body(int(self.model.geom(other).bodyid[0])).name)
            dist=float(np.linalg.norm(pos-self.grip))
            ball_array[slot]=[1,color,*pos,*lin,*ang,dist,int(bool({'left_finger','right_finger'}<=set(hits))),int('ramp' in hits)]
            ball_props[slot]=[radius,mass]; ball_valid[slot]=1
            ball_target[slot]=float(target_mask[color] if 0<=color<3 else 0)
            lane=int(np.clip(round((pos[0]-.48)/.075+.5),0,1)); seg=int(np.clip((.51-pos[1])/.70*16,0,15))
            track_mask[lane,seg]=1; track[lane,seg,:7]=[1,pos[0],pos[1],pos[2],*lin]
            track_color[lane,seg,color]=1; track_nearest[lane,seg]=min(track_nearest[lane,seg],max(0.,pos[1]+.1574715))
        adj=np.zeros((2,16,16))
        for lane in range(2):
            for i in range(15): adj[lane,i,i+1]=1
        bin_array=np.zeros((8,15)); bin_mask=np.zeros(8,dtype=np.int8)
        for slot,item in enumerate(bins[:8]):
            if item is None: continue
            site=item['site']; p=self.data.site(site).xpos.copy() if site in ('bin_target',) else np.asarray(item['pos'],dtype=float)
            v=np.zeros(3)
            if item.get('body'):
                v=self.data.body(item['body']).cvel[3:].copy(); p=self.data.body(item['body']).xpos.copy()
            cm=np.asarray(item['color_mask'],dtype=float)
            bin_array[slot]=[1,item['id'],*p,*v,*np.asarray(item['size']),*cm,item.get('count',0)]
            bin_mask[slot]=1
        q=self.data.qpos[self.qadr].copy(); qv=self.data.qvel[self.vadr].copy()
        tau=np.array([self.data.actuator(f'actuator{i}').force[0] for i in range(1,8)])
        site=self.data.site('grip'); quat=np.zeros(4); mujoco.mju_mat2Quat(quat,site.xmat)
        jv=np.zeros((3,self.model.nv)); jw=np.zeros_like(jv); mujoco.mj_jacSite(self.model,self.data,jv,jw,site.id)
        twist=np.r_[jv@self.data.qvel,jw@self.data.qvel]
        opening=np.array([sum(self.data.joint(f'finger_joint{i}').qpos[0] for i in (1,2)),sum(self.data.joint(f'finger_joint{i}').qvel[0] for i in (1,2))])
        forces=np.zeros((8,2)); contacts=np.zeros((8,2),dtype=np.int8)
        for i,item in enumerate(balls[:8]):
            if item is not None:
                names={self.model.body(int(self.model.geom(int(c.geom1 if self.model.geom(int(c.geom2)).name==item['geom'] else c.geom2)).bodyid[0])).name for c in self.data.contact if item['geom'] in (self.model.geom(int(c.geom1)).name,self.model.geom(int(c.geom2)).name)}
                contacts[i]=[int('left_finger' in names),int('right_finger' in names)]
        neighbors=other_arms or []
        arm_state=np.zeros((3,40)); arm_mask=np.zeros(3,dtype=np.int8)
        arm_state[arm_id,:37]=[1,*q,*qv,*tau,*self.grip,*quat,*twist,*opening]
        arm_mask[arm_id]=1
        for i,item in enumerate(neighbors[:3]):
            if i==arm_id: continue
            arm_state[i,:]=item; arm_mask[i]=1
        result={'robot':{'arms':arm_state,'arm_mask':arm_mask,'joint_limits':self.limits.copy(),'gripper_contacts':contacts,'contact_force_n':forces},
          'balls':{'state':ball_array,'valid_mask':ball_valid,'properties':ball_props,'target_match':ball_target},
          'track':{'cells':track,'cell_mask':track_mask,'color_presence':track_color,'nearest_pickup_distance_m':track_nearest,'adjacency':adj},
          'bins':{'state':bin_array,'valid_mask':bin_mask},'sorting':{'target_color_mask':target_mask.copy(),'arm_id':int(arm_id)},
          'unit_scales':{'position_m':1.,'linear_velocity_m_s':1.,'angle_rad':1.,'angular_velocity_rad_s':1.,'force_n':1.,'torque_nm':1.}}
        if include_diagnostics:
            result['diagnostics']={'time_s':float(self.data.time),'contacts':self.contacts(),'qfrc_constraint':self.data.qfrc_constraint.copy()}
        return result
    def contacts(self):
        hit=set(); ballid=self.ball_geom_id
        for contact in self.data.contact:
            ids=[int(contact.geom1),int(contact.geom2)]
            if ballid in ids:
                other=ids[1] if ids[0]==ballid else ids[0]
                hit.add(self.geom_body_names[other])
            # Diagnostics only; this variable-sized list is NOT an observation.
            if -float(contact.dist)>self.max_penetration:
                self.max_penetration=-float(contact.dist)
                self.max_penetration_pair={'state':self.state,'t':float(self.data.time),'geoms':[self.model.geom(i).name or str(i) for i in ids]}
            bnames=[self.geom_body_names[i] for i in ids]
            robot=[n for n in bnames if n.startswith('link') or n in ('hand','left_finger','right_finger')]
            if robot and 'ball_0' not in bnames and not ('link0' in bnames and 'world' in bnames):
                self.bad_robot_contacts.add('/'.join(sorted(bnames)))
        return hit
    def step(self):
        with self.physics_lock():
            self._physics_step()
        if self.hook: self.hook(self)
    def _physics_step(self):
        # Bias compensation goes THROUGH the original force-limited position actuators.
        desired=np.clip(self.target+self.data.qfrc_bias[self.vadr]/self.gains,self.limits[:,0],self.limits[:,1])
        self.data.ctrl[self.ctrl_adr[:7]]=desired
        self.data.ctrl[self.ctrl_adr[7]]=self.opening
        mujoco.mj_step(self.model,self.data)
        if not np.isfinite(self.data.qpos).all(): raise RuntimeError('Nonfinite physics')
        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied): raise RuntimeError('External applied force')
        if np.any(self.data.warning.number): raise RuntimeError(f'MuJoCo warning: {self.data.warning.number}')
        q=self.data.qpos[self.qadr]
        self.max_violation=max(self.max_violation,float(np.max(np.maximum(self.limits[:,0]-q,q-self.limits[:,1]))))
        hit=self.contacts(); both={'left_finger','right_finger'}<=hit
        self.bilateral_run=self.bilateral_run+self.model.opt.timestep if both else 0.
        self.max_bilateral_run=max(self.max_bilateral_run,self.bilateral_run)
        self.max_ball_z=max(self.max_ball_z,self.ball[2])
        obs=None
        if not self.fast_mode:
            obs=self.observations()
            self.max_speed=max(self.max_speed,np.linalg.norm(obs['balls']['state'][0,5:8]))
            self.max_spin=max(self.max_spin,np.linalg.norm(self.data.joint('ball_joint_0').qvel[3:]))
        force=np.abs(self.data.actuator_force[self.actuator_ids])
        self.max_force_excess=max(self.max_force_excess,float(np.max(force-self.force_limits)))
        if not self.fast_mode and self.data.time-self._last_record>=.02-1e-8:
            self.records.append({'t':float(self.data.time),'state':self.state,'ball':self.ball.tolist(),'ball_v':obs['balls']['state'][0,5:8].tolist(),
                'grip':self.grip.tolist(),'q':q.tolist(),'opening':float(obs['robot']['arms'][0,35]),'contacts':sorted(hit)})
            self._last_record=self.data.time
    def hold(self,seconds):
        for _ in range(round(seconds/self.model.opt.timestep)): self.step()
    def ik(self,position,seed=None):
        q=(self.target if seed is None else seed).copy()
        jp=np.zeros((3,self.model.nv)); jr=np.zeros_like(jp)
        for _ in range(180):
            self.ik_data.qpos[self.qadr]=q
            mujoco.mj_forward(self.model,self.ik_data)
            p=self.ik_data.site('grip').xpos; rot=self.ik_data.site('grip').xmat.reshape(3,3)
            err=np.r_[np.asarray(position)-p, .3*Rotation.from_matrix(ORIENTATION@rot.T).as_rotvec()]
            if np.linalg.norm(err)<.0001: break
            mujoco.mj_jacSite(self.model,self.ik_data,jp,jr,self.model.site('grip').id)
            jac=np.vstack([jp[:,self.vadr],.3*jr[:,self.vadr]])
            delta=jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*.0001,err)
            q=np.clip(q+np.clip(delta,-.08,.08),self.limits[:,0]+.02,self.limits[:,1]-.02)
        if np.linalg.norm(err[:3])>.002 or np.linalg.norm(err[3:])>.01:
            raise RuntimeError(f'IK unreachable {position}, residual {err}')
        return q
    def move(self,position,seconds,state):
        self.state=state
        p0=self.grip; n=max(2,int(seconds/.04))
        path=[]; seed=self.target.copy()
        # Cartesian straight line, minimum-jerk progress, bounded IK at every waypoint.
        for k in range(n+1):
            u=k/n; s=10*u**3-15*u**4+6*u**5
            seed=self.ik(p0+s*(np.array(position)-p0),seed); path.append(seed.copy())
        for k in range(n):
            for j in range(40):
                a=(j+1)/40; self.target=(1-a)*path[k]+a*path[k+1]; self.step()
        self.hold(.25)
    def save_trace(self,path): path.write_text(json.dumps(self.records),encoding='utf-8')


def execute(env,stop_after=None):
    result={'outcome':'grasp_failure','rolled':False,'stopped':False,'reached':False,'grasped':False,'lifted':False,'placed':False}
    env.state='wait'; stable=0.
    for _ in range(8000):
        env.step(); obs=env.observations(); b=obs['balls']['state'][0]
        settled=b[3]<-.12 and np.linalg.norm(b[5:8])<.025 and 'ramp' in env.contacts()
        stable=stable+env.model.opt.timestep if settled else 0.
        if stable>.35: break
    result['rolled']=bool(env.initial_ball[1]-env.ball[1]>.4 and env.max_spin>2.)
    result['stopped']=bool(stable>.35)
    result['pickup_xyz']=env.ball.tolist(); result['arrival_time_s']=float(env.data.time)
    result['rolling_max_speed_m_s']=float(env.max_speed); result['rolling_max_spin_rad_s']=float(env.max_spin)
    if stop_after=='roll' or not result['stopped']: return result
    p=env.ball.copy()
    env.move([p[0],p[1],.34],2.4,'approach')
    env.move(p+np.array([0.,0.,.001]),2.0,'descend')
    result['reach_error_m']=float(np.linalg.norm(env.grip-p)); result['reached']=result['reach_error_m']<.008
    if stop_after=='reach': return result
    env.state='close'; env.opening=0.; env.hold(1.2)
    result['grasped']=bool(env.max_bilateral_run>.15)
    result['grasp_contacts_s']=float(env.max_bilateral_run)
    if stop_after=='grasp': return result
    env.move([p[0],p[1],.34],2.4,'lift')
    result['lift_height_m']=float(env.ball[2]-p[2]); result['lifted']=bool(env.ball[2]>p[2]+.12 and np.linalg.norm(env.ball-env.grip)<.05 and {'left_finger','right_finger'}<=env.contacts())
    if not result['lifted']: return result
    result['outcome']='placement_failure'
    if stop_after=='lift': return result
    env.move([BIN[0],BIN[1],.34],2.8,'transfer')
    env.move([BIN[0],BIN[1],.21],1.6,'lower')
    env.state='release'; env.opening=255.; env.hold(.8)
    env.move([BIN[0],BIN[1],.36],1.6,'retract')
    env.move([p[0],p[1],.34],2.8,'return')
    env.state='wait_done'; env.hold(1.)
    b=env.observations()['balls']['state'][0]; pfinal=env.ball
    result['placed']=bool(abs(pfinal[0]-BIN[0])<.105-RADIUS and abs(pfinal[1]-BIN[1])<.105-RADIUS and .04<pfinal[2]<.09 and np.linalg.norm(b[5:8])<.02 and 'blue_bin' in env.contacts() and not {'left_finger','right_finger'}&env.contacts())
    result['outcome']='success' if result['placed'] else 'placement_failure'
    return result

def run_trial(dx=0.,dy=0.,stage=None,video=None,viewer=False):
    env=Environment(dx,dy); sink=None; view=None
    if video:
        from recording import Recorder
        sink=Recorder(env,video); env.hook=sink.step
    if viewer:
        import mujoco.viewer
        view=mujoco.viewer.launch_passive(env.model,env.data)
        env.physics_lock=view.lock
        with view.lock():
            view.cam.lookat[:]=[.32,-.03,.27]
            view.cam.distance=1.85; view.cam.azimuth=135; view.cam.elevation=-32
        start=time.perf_counter()
        def sync(e):
            if sink: sink.step(e)
            if view.is_running():
                view.sync(); time.sleep(max(0.,e.data.time-(time.perf_counter()-start)))
        env.hook=sync
    try: result=execute(env,stage)
    finally:
        if sink: sink.close()
        if view: view.close()
    result.update({'dx_m':dx,'dy_m':dy,'duration_s':float(env.data.time),'final_ball_xyz':env.ball.tolist(),
        'max_joint_limit_violation_rad':env.max_violation,'max_actuator_force_excess':env.max_force_excess,
        'max_contact_penetration_m':env.max_penetration,'max_penetration_pair':env.max_penetration_pair,'unexpected_robot_contacts':sorted(env.bad_robot_contacts)})
    if env.max_violation>1e-4 or env.max_force_excess>1e-6 or env.bad_robot_contacts:
        raise RuntimeError(f'Physics guardrail failed: {result}')
    return result,env

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=['demo','checks','trials','all'],default='demo')
    parser.add_argument('--video',action='store_true'); parser.add_argument('--viewer',action='store_true'); parser.add_argument('--output',default='results')
    args=parser.parse_args(); out=ROOT/args.output; out.mkdir(parents=True,exist_ok=True)
    if args.mode=='checks':
        rows=[]
        for stage in ['roll','reach','grasp','lift']:
            result,env=run_trial(stage=stage); result['stage']=stage
            needed={'roll':['rolled','stopped'],'reach':['rolled','stopped','reached'],'grasp':['rolled','stopped','reached','grasped'],'lift':['rolled','stopped','reached','grasped','lifted']}[stage]
            result['component_pass']=all(result[k] for k in needed)
            result['outcome']='component_pass' if result['component_pass'] else 'component_failure'
            rows.append(result); print(json.dumps(result),flush=True)
            env.save_trace(out/f'check_{stage}_trace.json')
        (out/'checks.json').write_text(json.dumps(rows,indent=2))
        if not all(r['component_pass'] for r in rows): raise SystemExit('Component check failed')
        return
    result,env=run_trial(video=out/'demo.mp4' if args.video else None,viewer=args.viewer)
    print(json.dumps(result),flush=True); (out/'demo.json').write_text(json.dumps(result,indent=2)); env.save_trace(out/'demo_trace.json')
    observation=env.observations()
    flat_observation={f'{group}_{key}':value for group,fields in observation.items() if isinstance(fields,dict) for key,value in fields.items()}
    flat_observation.update({key:value for key,value in observation.items() if not isinstance(value,dict)})
    np.savez(out/'observation_example.npz',**flat_observation)
    if args.mode in ('trials','all'):
        if result['outcome']!='success': raise SystemExit('Demo failed. Trials not started; diagnose with bounded fixes.')
        rng=np.random.default_rng(20261118); rows=[]
        for i in range(10):
            dx,dy=rng.uniform([-.006,-.015],[.006,.015]); r,e=run_trial(dx,dy); r['trial']=i+1; rows.append(r)
            e.save_trace(out/f'trial_{i+1:02d}_trace.json'); print(json.dumps(r),flush=True)
        (out/'trials.json').write_text(json.dumps(rows,indent=2))
        keys=['trial','dx_m','dy_m','outcome','rolled','stopped','reached','grasped','lifted','placed','lift_height_m','max_joint_limit_violation_rad','max_actuator_force_excess']
        with (out/'trials.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
        summary={k:sum(r['outcome']==k for r in rows) for k in ['success','grasp_failure','placement_failure']}
        (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(summary,flush=True)

if __name__=='__main__': main()

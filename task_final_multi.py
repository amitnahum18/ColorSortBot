"""Isolated physical multi-arm extension of verified controllers; no training."""
from pathlib import Path
import argparse,copy,csv,json,sys,types,xml.etree.ElementTree as ET
import numpy as np
import task4f27b as old
import task4f24c as refpair
import task4f26a4_env as refenv
import task4f26a5_feed as feed
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/final_multi'

def module(name,filename,changes):
    source=(ROOT/filename).read_text(encoding='utf-8-sig')
    for a,b in changes:
        if a not in source:raise RuntimeError(f'missing patch anchor: {a[:70]}')
        source=source.replace(a,b)
    m=types.ModuleType(name);m.__file__=str(ROOT/filename);sys.modules[name]=m
    exec(compile(source,str(ROOT/filename),'exec'),m.__dict__)
    return m

def setup(n=3,strategy='existing'):
    arms=tuple(['arm_a','arm_b','arm_c','arm_d'][:n])
    extras=arms[2:]
    d=module('final_dual','task4f24b.py',[
      ('(("arm_a", ""), ("arm_b", "arm_b__"))',repr(tuple((a,'' if a=='arm_a' else a+'__') for a in arms))),
      ('not name.startswith("arm_b__")','not name.startswith("arm_")'),
      ('mujoco.mj_resetData(self.model, self.data)','\n        for extra in '+repr(extras)+':\n            self.arms[extra]["orientation"] = self.arms["arm_a"]["orientation"].copy()\n        mujoco.mj_resetData(self.model, self.data)')])
    # Build manager workspaces for the translated arm-A cells.
    original_manager=d.default_task_manager
    def manager():
        tm=original_manager()
        for i,a in enumerate(extras):
            shift=np.array([1.8*(i+1),0,0])
            tm.arms[a]=d.ArmRecord(a,workspace=(np.array([.14,-.24,.08])+shift,np.array([.54,.10,.40])+shift))
        return tm
    d.default_task_manager=manager
    p=module('final_pair','task4f24c.py',[
      ('len(colors) != 2','len(colors) != len(BALL_IDS)'),
      ('import task4f24b as dual','import final_dual as dual'),
      ('for arm_id in ("arm_a", "arm_b"):', 'for arm_id in BALL_IDS:'),
      ('color_by_arm = {"arm_a": colors[0], "arm_b": colors[1]}','color_by_arm = dict(zip(BALL_IDS, colors))'),
      ('positions = {"arm_a":','positions = {"arm_a":'),
      ('[.20, -.58, .095], [1.08, .74, .72]', 'np.array([.20, -.58, .095])+SHIFT.get(arm_id,0), np.array([1.08, .74, .72])+SHIFT.get(arm_id,0)')])
    p.SHIFT={a:np.array([1.8*(i+1),0,0]) for i,a in enumerate(extras)}
    for a in extras:
        p.BALL_IDS[a]='ball_'+str(arms.index(a))
        p.BIN_BODY[a]={c:a+'__'+refpair.BIN_BODY['arm_a'][c] for c in p.COLORS}
        p.BIN_SITE[a]={c:a+'__'+refpair.BIN_SITE['arm_a'][c] for c in p.COLORS}
        p.BIN_COLOR.update({v:c for c,v in p.BIN_BODY[a].items()})
    env=module('final_env','task4f26a4_env.py',[
      ('import task4f24c as pair','import final_pair as pair'),
      ('ARMS = ("arm_a", "arm_b")','ARMS = '+repr(arms))])
    original_options=env.rollout_options
    def options(starts,**kw):
        for a in extras:
            env.WORKSPACE[a]=manager().arms[a].workspace
        return original_options(starts,**kw)
    env.rollout_options=options
    b=module('final_outfeed','task4f27b.py',[
      ('import task4f24b as dual','import final_dual as dual'),
      ('import task4f24c as pair','import final_pair as pair'),
      ('ARMS = ("arm_a", "arm_b")','ARMS = '+repr(arms)),
      ('__import__("task4f26a4_env")','__import__("final_env")'),
      ('from task4f26a4_env import rollout_options','from final_env import rollout_options'),
      ('while len(tickets)<2','while len(tickets)<len(ARMS)'),
      ('free=min(2,pool.free_count)','free=min(len(ARMS)-len(tickets),pool.free_count)'),
      ('due[:2-len(tickets)]','due[:len(ARMS)-len(tickets)]'),
      ('len(tickets)>=2','len(tickets)>=len(ARMS)'),
      ('while sim.data.time+1e-9<next_s:', 'while sim.data.time<next_s:'),
      ('arm=ARMS[ticket.sequence%2]','arm=ASSIGN_ORDER[j]'),
      ('starts=[]; identifiers={}; slots={}; rows_by_ticket={}',
       'ASSIGN_ORDER = choose_arms(tickets, sort_rows)\n            starts=[]; identifiers={}; slots={}; rows_by_ticket={}'),
      ('sign=-1 if arm=="arm_a" else 1','sign=1 if arm=="arm_b" else -1'),
      ('sign = -1 if arm == "arm_a" else 1','sign = 1 if arm == "arm_b" else -1'),
      ('case=feeder_ref.case("stationary",500+ticket.sequence,arm,ticket.color,0.)',
       'case=feeder_ref.case("stationary",500+ticket.sequence,"arm_a" if arm not in ("arm_a","arm_b") else arm,ticket.color,0.)\n                case=replace(case,arm=arm)')])
    b.OUT=OUT/f'{n}arms_{strategy}'
    def choose(tickets,rows):
        remaining=list(arms);order=[]
        for t in tickets:
            if strategy=='existing':chosen=remaining[0]
            else:
                def score(a):
                    prior=[r for r in rows if r['arm']==a and (strategy!='minimum_completion' or r['color']==t.color)]
                    estimate=np.mean([r.get('arm_cycle_s') or r['sort_cycle_s'] for r in prior]) if prior else (6.5 if a!='arm_b' else 6.)
                    return (0. if strategy=='earliest_available' else estimate,arms.index(a))
                chosen=min(remaining,key=score)
            order.append(chosen);remaining.remove(chosen)
        return order
    b.choose_arms=choose
    build_original=old.build_outfeed_scene
    def build(path,pool_size):
        base=build_original(path,pool_size);tree=ET.parse(base);root=tree.getroot();world=root.find('worldbody')
        visual=root.find('visual')
        if visual is None:visual=ET.SubElement(root,'visual')
        viewport=visual.find('global')
        if viewport is None:viewport=ET.SubElement(visual,'global')
        viewport.set('offwidth','1920');viewport.set('offheight','1080')
        for i,a in enumerate(extras):
            shift=np.array([1.8*(i+1),0,0]);prefix=a+'__'
            originals=[node for node in list(world) if node.get('name')=='link0' or node.get('name') in refpair.BIN_BODY['arm_a'].values() or node.get('name','').startswith(('outfeed_arm_a_','outfeed_table_panel_'))]
            clones=[copy.deepcopy(x) for x in originals]
            sections=[]
            for tag in ('tendon','equality','actuator','contact'):
                parent=root.find(tag)
                if parent is not None:
                    for node in list(parent):
                        vals=' '.join(node.attrib.values())
                        if any(e+'__' in vals for e in extras):continue
                        if 'arm_b' not in vals and 'drain_gate_arm_b' not in vals and not node.get('name','').startswith('drain_gate_arm_a'):
                            # Clone only robot-associated constraints / actuators.
                            if any(k in vals for k in ('joint','split','link')):sections.append((parent,copy.deepcopy(node)))
                        elif node.get('name','').startswith('drain_gate_arm_a'):sections.append((parent,copy.deepcopy(node)))
            names={z.get('name'):prefix+z.get('name') for x in clones+[x[1] for x in sections] for z in x.iter() if z.get('name')}
            for x in clones+[x[1] for x in sections]:
                for z in x.iter():
                    for k,v in list(z.attrib.items()):
                        if k not in ('mesh','material','class','childclass') and v in names:z.set(k,names[v])
            for node in clones:
                pos=np.fromstring(node.get('pos','0 0 0'),sep=' ')+shift;node.set('pos',' '.join(map(str,pos)));world.append(node)
            for parent,node in sections:parent.append(node)
        tree.write(path,encoding='utf-8',xml_declaration=True);return path
    b.build_outfeed_scene=build
    b.configure_gates=lambda sim: [sim.data.ctrl.__setitem__(sim.model.actuator(('' if a in ('arm_a','arm_b') else a+'__')+b.GATE_PREFIX+('arm_a' if a in extras else a)+'_'+c+'_act').id,0.) for a in arms for c in p.COLORS]
    # Alias translated gate names to the controller's generic arm IDs in XML.
    raw_build=b.build_outfeed_scene
    def names_build(path,pool_size):
        raw_build(path,pool_size)
        txt=Path(path).read_text()
        for a in extras:txt=txt.replace(a+'__drain_gate_arm_a_', 'drain_gate_'+a+'_')
        Path(path).write_text(txt);return path
    b.build_outfeed_scene=names_build
    b.configure_gates=lambda sim:[sim.data.ctrl.__setitem__(sim.model.actuator('drain_gate_'+a+'_'+c+'_act').id,0.) for a in arms for c in p.COLORS]
    orig_incoming=feed.incoming_position
    feed.incoming_position=lambda sim,a,t: np.asarray(t.position_xyz_m)+p.SHIFT[a] if a in extras else orig_incoming(sim,a,t)
    orig_policy=feed.policy
    feed.policy=lambda label:(lambda sim,a,bid,c,state:None if a in extras else orig_policy(label)(sim,a,bid,c,state))
    # Existing return planner reads BIN_SITE from the reference module.
    refpair.BIN_SITE.update(p.BIN_SITE);refpair.BIN_BODY.update(p.BIN_BODY)
    return b

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arms',type=int,default=3);ap.add_argument('--count',type=int,default=10);ap.add_argument('--seed',type=int,default=42729001);ap.add_argument('--strategy',default='existing');ap.add_argument('--record',action='store_true');a=ap.parse_args()
    b=setup(a.arms,a.strategy);b.OUT.mkdir(parents=True,exist_ok=True)
    recorder=Recorder(b.OUT,a.arms) if a.record else None
    try:
        r=b.run_integrated(a.count,8,a.seed,drain_after_placement=True,run_id=str(a.seed),frame_callback=recorder);b.save_integrated(r,a.count)
        print(json.dumps({k:v for k,v in r.items() if not k.endswith('_rows')},indent=2))
    except Exception as exc:
        (b.OUT/f'failure_{a.seed}.json').write_text(json.dumps({'type':type(exc).__name__,'error':str(exc)},indent=2));raise
    finally:
        if recorder:recorder.close()

class Recorder:
    def __init__(self,out,n):
        import imageio.v2 as imageio
        self.out=out;self.n=n;self.renderer=None;self.last=None;self.frame=0
        self.writer=imageio.get_writer(out/'final_excerpt.mp4',fps=30,codec='libx264',pixelformat='yuv420p',macro_block_size=None,ffmpeg_params=['-preset','veryfast','-crf','19','-threads','2'])
    def __call__(self,sim,states):
        import mujoco,cv2
        if sim.data.time>20:return
        if self.renderer is None:
            self.renderer=mujoco.Renderer(sim.model,height=1080,width=1920)
            self.camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(self.camera)
            self.camera.lookat[:]=[1.6 if self.n==3 else 2.4,0.,.1]
            self.camera.distance=5.6 if self.n==3 else 7.;self.camera.azimuth=110;self.camera.elevation=-32
        if self.frame/30>sim.data.time:return
        self.renderer.update_scene(sim.data,camera=self.camera);im=self.renderer.render().copy()
        cv2.rectangle(im,(0,0),(1920,94),(12,23,35),-1)
        cv2.putText(im,f'ColorSortBot | {self.n} PHYSICAL ARMS | SIM {sim.data.time:.2f}s',(55,60),cv2.FONT_HERSHEY_SIMPLEX,1.,(235,245,255),2,cv2.LINE_AA)
        # Hold the last sampled frame across physics intervals outside the arm controller.
        while self.frame/30<=sim.data.time and self.frame<600:
            self.writer.append_data(self.last if self.last is not None else im);self.frame+=1
        self.last=im
        if 4<sim.data.time<5:
            import imageio.v2 as imageio
            imageio.imwrite(self.out/'scene.png',im)
    def close(self):
        self.writer.close()
        if self.renderer:self.renderer.close()
if __name__=='__main__':main()

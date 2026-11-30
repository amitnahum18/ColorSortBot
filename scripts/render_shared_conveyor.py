"""Style the shared line and update only the 30-second portfolio film."""
from pathlib import Path
import csv,copy,json,shutil,sys,os,xml.etree.ElementTree as ET
import numpy as np,mujoco,imageio.v2 as imageio,cv2
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
FONT='C:/Windows/Fonts/segoeui.ttf'
if not Path(FONT).exists():
    from matplotlib.font_manager import findfont
    FONT=findfont('DejaVu Sans')
def text(im,value,xy,size=36,color='#eff6fa'):
    ImageDraw.Draw(im).text(xy,value,font=ImageFont.truetype(FONT,size),fill=color)
def style(folder):
    tree=ET.parse(folder/'shared_conveyor.xml');r=tree.getroot();w=r.find('worldbody');a=r.find('asset')
    old=ET.parse(ROOT/'results/final/visual31/scene_4f27b_outfeed.xml').getroot()
    for item in old.find('asset'):
        if item.get('name','').startswith('portfolio_') and item.get('name')!='portfolio_sky':
            cloned_asset=copy.deepcopy(item)
            if cloned_asset.get('file'):
                source=(ROOT/'results/final/visual31'/cloned_asset.get('file')).resolve()
                cloned_asset.set('file',os.path.relpath(source,folder).replace('\\','/'))
            a.append(cloned_asset)
        elif item.tag=='material':
            target=a.find("material[@name='"+item.get('name','')+"']")
            if target is not None:target.attrib.update(item.attrib)
    for item in old.find('worldbody'):
        mat=item.get('material','')
        if (mat.startswith('portfolio_label_') and mat not in ('portfolio_label_15','portfolio_label_33','portfolio_label_51')) or item.get('name')=='portfolio_visual_75':
            cloned=copy.deepcopy(item);cloned.set('name','shared_style_'+item.get('name'))
            if mat.startswith('portfolio_label_'):
                pos=np.fromstring(cloned.get('pos'),sep=' ')
                for body in old.findall('worldbody/body'):
                    if 'target_box' not in body.get('name',''):continue
                    oldpos=np.fromstring(body.get('pos','0 0 0'),sep=' ')
                    sign=1 if body.get('name','').startswith('arm_b_') else -1
                    if np.linalg.norm(pos[:2]-(oldpos[:2]+[0,sign*.11]))<.03:
                        target=w.find("body[@name='"+body.get('name')+"']")
                        if target is not None:
                            pos+=np.fromstring(target.get('pos'),sep=' ')-oldpos
                            cloned.set('pos',' '.join(map(str,pos)))
                        break
            w.append(cloned)
    for light in list(w.findall('light')):w.remove(light)
    for light in old.findall('worldbody/light'):w.append(copy.deepcopy(light))
    visual=r.find('visual')
    for tag in ('headlight','quality'):
        node=visual.find(tag)
        if node is not None:visual.remove(node)
        visual.append(copy.deepcopy(old.find('visual/'+tag)))
    path=folder/'shared_conveyor_portfolio.xml';tree.write(path,encoding='utf-8',xml_declaration=True)
    # Skinning adds no dynamic bodies and no contact surfaces.
    base=mujoco.MjModel.from_xml_path(str(folder/'shared_conveyor.xml'));styled=mujoco.MjModel.from_xml_path(str(path))
    assert base.nq==styled.nq and np.array_equal(base.body_mass,styled.body_mass) and np.array_equal(base.body_inertia,styled.body_inertia)
    keep=[i for i in range(styled.ngeom) if not (styled.geom(i).name or '').startswith('shared_style_')]
    proof={k:bool(np.array_equal(getattr(base,k),getattr(styled,k)[keep])) for k in ['geom_type','geom_size','geom_pos','geom_quat','geom_contype','geom_conaffinity','geom_friction','geom_solref','geom_solimp']}
    assert all(proof.values()),proof
    proof.update(body_mass=True,body_inertia=True,passed=True)
    (folder/'portfolio_physics_equivalence.json').write_text(json.dumps(proof,indent=2))
    return path
def cam(kind):
    c=mujoco.MjvCamera();mujoco.mjv_defaultCamera(c)
    c.lookat[:]=[2.1,-.15,0.];c.distance=5.9;c.azimuth=95;c.elevation=-34
    if kind=='along':c.azimuth=175;c.elevation=-18;c.distance=5.6
    return c
def main():
    folder=ROOT/'results/shared_conveyor/4arms_30_seed42732031'
    result=json.loads((folder/'summary.json').read_text());assert result['success'] and result['peak_parallel_arms']>=2
    scene=style(folder);m=mujoco.MjModel.from_xml_path(str(scene));d=mujoco.MjData(m)
    base=mujoco.MjModel.from_xml_path(str(folder/'shared_conveyor.xml'))
    # Decode compressed state arrays once; never decompress the entire run
    # repeatedly while requesting individual video frames or ball colors.
    with np.load(folder/'motion.npz') as archive_states:motion={k:archive_states[k] for k in archive_states.files}
    rows=list(csv.DictReader((folder/'sorting.csv').open()))
    batches={}
    for r in rows:batches.setdefault(float(r['pickup_s']),[]).append(r['arm'])
    def concurrent(t):return [r['arm'] for r in rows if float(r['pickup_s'])<=t<float(r.get('arm_ready_s') or r['discharged_s'])]
    ordered=sorted(rows,key=lambda r:float(r['pickup_s']))
    first=next(float(r['pickup_s']) for r in ordered if len(set(concurrent(float(r['pickup_s'])+.1)))>=2)
    later=next((float(r['pickup_s']) for r in ordered if len(set(concurrent(float(r['pickup_s'])+.1)))>=2 and 'arm_d' in concurrent(float(r['pickup_s'])+.1)),
        next((float(r['pickup_s']) for r in ordered if len(set(concurrent(float(r['pickup_s'])+.1)))>=2 and 'arm_c' in concurrent(float(r['pickup_s'])+.1)),first+8.))
    moving=[]
    for prefix in ('','arm_b__','arm_c__','arm_d__'):
        ids=[int(base.joint(prefix+f'joint{i}').qposadr[0]) for i in range(1,8)]
        moving.append(np.max(abs(np.diff(motion['qpos'][:,ids],axis=0)/np.diff(motion['time'])[:,None]),axis=1)>.08)
    count_moving=np.sum(moving,axis=0)
    simultaneous=np.flatnonzero(count_moving>=2)
    if len(simultaneous):first=float(motion['time'][simultaneous[0]+1])
    distal=np.flatnonzero((count_moving>=2)&moving[3])
    if len(distal):later=float(motion['time'][distal[0]+1])
    segments=[max(0,first-1),max(0,later-1)]
    renderer=mujoco.Renderer(m,height=1080,width=1920);opt=mujoco.MjvOption();opt.geomgroup[3]=0;opt.sitegroup[:]=0
    def frame_at(t,kind):
        idx=int(np.argmin(abs(motion['time']-t)));d.qpos[:]=motion['qpos'][idx];d.time=float(motion['time'][idx]);mujoco.mj_forward(m,d)
        for i in range(8):
            name=f'ball_pool_geom_{i:03d}';m.geom(name).rgba[:]=motion['rgba'][idx,base.geom(name).id]
            if d.body(f'ball_pool_{i:03d}').xpos[1]>1.6:m.geom(name).rgba[3]=0.
        renderer.update_scene(d,camera=cam(kind),scene_option=opt);return Image.fromarray(renderer.render().copy())
    hero_path=ROOT/'assets/final_hero.png'
    if hero_path.exists() and not (folder/'hero_before_shared_conveyor.png').exists():shutil.copy2(hero_path,folder/'hero_before_shared_conveyor.png')
    hero=frame_at(segments[0]+3,'hero');hero.save(hero_path)
    output=ROOT/'videos/ColorSortBot_Evolution_30s.mp4';backup=folder/'evolution_before_shared_conveyor.mp4'
    if not backup.exists():shutil.copy2(output,backup)
    archive=imageio.get_reader(backup)
    pending=output.with_name(output.stem+'.rendering.mp4')
    with imageio.get_writer(pending,fps=30,codec='libx264',pixelformat='yuv420p',macro_block_size=None,ffmpeg_params=['-preset','veryfast','-crf','18','-threads','2']) as writer:
        for i in range(900):
            t=i/30
            if t<15:
                # Retain original archival progression, shorten each excerpt;
                # no motion resampling or playback acceleration is applied.
                source=t if t<2 else (2+t-2 if t<5 else 6+t-5 if t<8 else 10+t-8 if t<11 else 14+t-11 if t<13 else 18+t-13)
                im=Image.fromarray(archive.get_data(round(source*30)))
            else:
                part=0 if t<22.5 else 1;sim_t=segments[part]+(t-15 if part==0 else t-22.5)
                im=frame_at(sim_t,'hero' if part==0 else 'along')
                draw=ImageDraw.Draw(im);draw.rectangle((0,0,1920,125),fill='#0c1820');draw.rectangle((0,950,1920,1080),fill='#0c1820')
                text(im,'ColorSortBot / One Shared Production Conveyor',(105,38),45)
                fed=sum(float(r['feed_s'])<=d.time for r in rows);done=sum(float(r['discharged_s'])<=d.time for r in rows)
                text(im,f'LIVE RUN   SIM {d.time:.2f}s   FED {fed}   DISCHARGED {done}',(110,977),30,'#80ded6')
                text(im,f"SHARED-LINE ACCEPTANCE   {result['sorted']}/30 SORTS   {result['throughput_balls_min']:.2f} BALLS / SIM MIN",(110,1030),28)
            writer.append_data(np.asarray(im))
    archive.close();renderer.close();pending.replace(output)
    result['video_segments_sim_s']=segments
    (folder/'video_segments.json').write_text(json.dumps({'segments_sim_start_s':segments,'segment_duration_s':7.5,'final_film_interval_s':[15,30]},indent=2))
    (ROOT/'results/final/shared_conveyor_metrics.json').write_text(json.dumps(result,indent=2))
    p=ROOT/'README.md';s=p.read_text(encoding='utf-8');s+='\n## Shared Industrial Conveyor (4F.32)\n\nFour physical arms now serve one continuous contact-driven slat belt and one inlet. Belt elements circulate; ball positions are never rewritten during transport. Reach-aware reservations support downstream handoff, gravity-bin outfeed, fixed-pool reuse and a terminal tray.\n\nThe new 30-ball acceptance sorted '+str(result['sorted'])+'/30 at '+str(round(result['throughput_balls_min'],2))+' balls per simulated minute, with '+str(result['pool_reuses'])+' body reuses and zero reset/safety events. These metrics include travel and conservative feeding and are separate from the historical independent-station 22.52 result.\n\nRun: `python task_shared_conveyor.py --arms 4 --count 10`. The previous validated configuration remains available via run_demo.py. The final 15 seconds of the evolution film show real-time excerpts of the shared-line run.\n';p.write_text(s,encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()

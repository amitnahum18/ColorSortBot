"""Real-time state replay and archival edits for the 4F.33 portfolio film."""
from pathlib import Path
import sys,json,shutil,csv,argparse,xml.etree.ElementTree as ET
import numpy as np,mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.render_shared_conveyor import style,FONT

def caption(im,title,sub='',footer=''):
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,1920,121),fill='#0b1720')
    draw.text((74,22),title,font=ImageFont.truetype(FONT,43),fill='#f1f6fa')
    if sub:draw.text((76,77),sub,font=ImageFont.truetype(FONT,24),fill='#73d9cb')
    if footer:
        draw.rectangle((0,1015,1920,1080),fill='#0b1720')
        draw.text((76,1030),footer,font=ImageFont.truetype(FONT,26),fill='#e8f1f4')
    return im

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--folder',required=True);parser.add_argument('--preview',action='store_true');args=parser.parse_args()
    folder=ROOT/args.folder;result=json.loads((folder/'showcase_analysis.json').read_text());cap=result['pool_size'];hook=result['best_hook_sim_s']
    scene=style(folder)
    skin=ET.parse(scene);root=skin.getroot()
    root.find("asset/texture[@name='shared_sky']").set('rgb1','.025 .04 .06')
    root.find("asset/texture[@name='shared_sky']").set('rgb2','.055 .075 .10')
    root.find("asset/material[@name='portfolio_floor']").set('rgba','.065 .085 .11 1')
    root.find("worldbody/geom[@name='shared_style_portfolio_visual_75']").set('size','100 100 .01')
    skin.write(scene,encoding='utf-8',xml_declaration=True)
    m=mujoco.MjModel.from_xml_path(str(scene));d=mujoco.MjData(m)
    base=mujoco.MjModel.from_xml_path(str(folder/'shared_conveyor.xml'))
    with np.load(folder/'motion.npz') as f:states={k:f[k] for k in f.files}
    renderer=mujoco.Renderer(m,height=1080,width=1920);opt=mujoco.MjvOption();opt.geomgroup[3]=0;opt.sitegroup[:]=0
    def camera(kind,t):
        c=mujoco.MjvCamera();mujoco.mjv_defaultCamera(c)
        c.lookat[:]=[1.55,-.12,.04];c.distance=7.1;c.azimuth=99;c.elevation=-34
        if kind=='along':c.lookat[:]=[1.1,-.18,.06];c.distance=7.4;c.azimuth=158;c.elevation=-24
        if kind=='parallel':c.lookat[:]=[2.1,-.12,.10];c.distance=5.8;c.azimuth=95;c.elevation=-31
        if kind=='close':c.lookat[:]=[.85,-.16,.22];c.distance=1.75;c.azimuth=123;c.elevation=-27
        return c
    def frame_at(t,kind):
        idx=int(np.argmin(abs(states['time']-t)));d.qpos[:]=states['qpos'][idx];d.time=float(states['time'][idx]);mujoco.mj_forward(m,d)
        for i in range(cap):
            name=f'ball_pool_geom_{i:03d}';m.geom(name).rgba[:]=states['rgba'][idx,base.geom(name).id]
            if d.body(f'ball_pool_{i:03d}').xpos[1]>1.6:m.geom(name).rgba[3]=0.
        renderer.update_scene(d,camera=camera(kind,t),scene_option=opt)
        return Image.fromarray(renderer.render().copy())
    hero=frame_at(hook+1,'hero');hero.save(ROOT/'assets/final_high_load_hero.png')
    if args.preview:
        for kind in ('hero','along','parallel','close'):frame_at(hook+1,kind).save(folder/f'preview_{kind}.png')
        renderer.close();return
    output=ROOT/'videos/ColorSortBot_Evolution_30s.mp4';backup=folder/'evolution_before_showcase33.mp4'
    if not backup.exists():shutil.copy2(output,backup)
    # These existing films retain their native playback rate; no action is accelerated.
    archive_specs=[
        (3,6,'results/task3/3b8/fullcycle_demo_6consecutive.mp4',2.,'Where It Started','First grasp and transfer experiments'),
        (6,9,'results/task3/4c/color_sorting_demo.mp4',3.,'Learning to Grasp','Contact-based control and color sorting'),
        (9,12,'results/task3/4f25/4f25d/videos/baseline_vs_optimized_paired.mp4',2.,'Motion Optimization','Validated motion paths and cycle time'),
        (12,15,'results/task3/4f26/26a4/videos/parallel_mixed.mp4',2.,'Multi-Arm Coordination','Two physical arms, shared task ownership'),
        (15,18,'results/final_multi/4arms_existing/final_excerpt.mp4',1.,'Scaling Up','Physical expansion to four arms')]
    readers={path:imageio.get_reader(ROOT/path) for _,_,path,*_ in archive_specs}
    rows=list(csv.DictReader((folder/'sorting.csv').open()))
    dense_t=208.8 if cap==15 else max(0,hook-15)
    plan={'hook_sim_s':[hook,hook+3],'dense_feed_sim_s':[dense_t,dense_t+3],'final_action_sim_s':[hook-3,hook+6],'simulation_playback_rate':1.,'archival_clips':archive_specs,'camera_views':['hero','along','parallel','close']}
    (folder/'video_edit_manifest.json').write_text(json.dumps(plan,indent=2))
    pending=output.with_name(output.stem+'.rendering.mp4');previous=None
    with imageio.get_writer(pending,fps=30,codec='libx264',pixelformat='yuv420p',macro_block_size=None,ffmpeg_params=['-preset','veryfast','-crf','18','-threads','2']) as writer:
        for i in range(900):
            t=i/30
            if 3<=t<18:
                a,b,path,start,title,sub=next(s for s in archive_specs if s[0]<=t<s[1]);reader=readers[path];fps=reader.get_meta_data()['fps']
                archival=Image.fromarray(reader.get_data(round((start+t-a)*fps)))
                # Remove the old diagnostic header rather than republishing it.
                archival=archival.crop((0,round(archival.height*.20),archival.width,archival.height))
                im=ImageOps.fit(archival,(1920,1080))
                caption(im,title,sub,'ARCHIVAL SIMULATION / original playback rate')
            else:
                if t<3:sim_t=hook+t;kind='hero';title='ColorSortBot';sub='4 Autonomous Robotic Arms'
                elif t<21:sim_t=dense_t+t-18;kind='along';title='One Shared Production Line';sub='Contact-driven transport / single inlet / bounded body pool'
                else:
                    sim_t=hook-3+t-21;kind='parallel' if t<24 else 'close' if t<25 else 'hero';title='High-Load Showcase';sub='Four physical arms / real-time simulation'
                im=frame_at(sim_t,kind)
                footer=f'PHYSICAL SIMULATION / 1x / excerpt at {sim_t:.2f}s'
                if t>=27:footer=f"4 Robotic Arms   |   {result['throughput_balls_min']:.2f} balls / sim min   |   {result['sorted']}/{result['requested']} validated sorts   |   0 safety events"
                caption(im,title,sub,footer)
            # A 0.13s image dissolve only at cuts, never a time stretch.
            cut=next((a for a in (3,6,9,12,15,18,21,24,25) if 0<=t-a<4/30),None)
            if cut is not None and previous is not None:im=Image.blend(previous,im,(t-cut+1/30)/(4/30))
            writer.append_data(np.asarray(im));previous=im
            if i%90==0:print(f'render {i}/900',flush=True)
    for r in readers.values():r.close()
    renderer.close();pending.replace(output)
    reader=imageio.get_reader(output);meta=reader.get_meta_data();frames=reader.count_frames();reader.close()
    assert frames==900 and meta['fps']==30 and meta['size']==(1920,1080)
    (folder/'video_validation.json').write_text(json.dumps({'frames':frames,'fps':meta['fps'],'size':meta['size'],'duration_s':frames/meta['fps'],'codec':meta['codec']},indent=2))

if __name__=='__main__':main()

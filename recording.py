"""Record actual MuJoCo frames. Rendering is never an input to the controller."""
from pathlib import Path
import hashlib, json
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

class Recorder:
    def __init__(self,env,path,title='ColorSortBot | Official Franka Panda | Physical pick & place'):
        self.env=env; self.path=Path(path); self.title=title; self.fps=25; self.next=0.; self.frame_count=0
        self.renderer=mujoco.Renderer(env.model,height=720,width=1280)
        try:
            from OpenGL import GL
            self.gl_renderer=GL.glGetString(GL.GL_RENDERER).decode()
        except Exception:
            self.gl_renderer='unavailable'
        self.camera=mujoco.MjvCamera(); self.camera.lookat[:]=[.32,-.03,.27]
        self.camera.distance=1.85; self.camera.azimuth=135; self.camera.elevation=-32
        self.option=mujoco.MjvOption(); self.option.geomgroup[3]=0
        self.writer=imageio.get_writer(str(path),fps=self.fps,codec='libx264',quality=8,macro_block_size=16)
        try:
            self.font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',24)
            self.small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
        except OSError: self.font=self.small=ImageFont.load_default()
        self.saved=set()
    def step(self,env):
        if env.data.time+1e-8<self.next: return
        self.next+=1/self.fps
        self.renderer.update_scene(env.data,camera=self.camera,scene_option=self.option)
        frame=Image.fromarray(self.renderer.render()); draw=ImageDraw.Draw(frame)
        draw.rectangle((0,0,1280,78),fill=(14,21,30))
        draw.text((24,10),self.title,font=self.font,fill='white')
        draw.text((24,45),f't = {env.data.time:5.2f} s   |   {env.state.upper()}   |   CPU physics, 1 ms timestep',font=self.small,fill=(145,195,245))
        draw.rectangle((0,670,1280,720),fill=(14,21,30))
        b=env.ball; touch=env.contacts(); grip='BOTH FINGERS' if {'left_finger','right_finger'}<=touch else ', '.join(sorted(touch)) or 'FREE FLIGHT'
        draw.text((24,682),f'Ball xyz: {b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f} m   |   Contact: {grip}',font=self.small,fill='white')
        arr=np.asarray(frame); self.writer.append_data(arr); self.frame_count+=1
        if env.state not in self.saved:
            self.saved.add(env.state); frame.save(self.path.parent/f'frame_{env.state}.png')
    def reset_segment(self):
        self.next=0.
    def close(self):
        self.writer.close(); self.renderer.close()
        metadata={'width':1280,'height':720,'fps':self.fps,'frames':self.frame_count,
            'duration_s':self.frame_count/self.fps,'physics':'MuJoCo CPU','renderer':self.gl_renderer,
            'sha256':hashlib.sha256(self.path.read_bytes()).hexdigest()}
        self.path.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2))

"""Replay recorded MuJoCo states at 1x; this is a replay, not a new experiment."""
from pathlib import Path
import argparse,time
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'results/showcase33/cap_15/4arms_20_seed42733015'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',type=float,default=318.7)
    parser.add_argument('--duration',type=float,default=10.)
    parser.add_argument('--full',action='store_true',help='Replay the complete recorded 20-ball pilot')
    parser.add_argument('--check',action='store_true',help='Validate scene and recording without opening a window')
    args=parser.parse_args()
    if args.duration<=0:parser.error('--duration must be positive')
    scene=FOLDER/'shared_conveyor_portfolio.xml'
    model=mujoco.MjModel.from_xml_path(str(scene));data=mujoco.MjData(model)
    base=mujoco.MjModel.from_xml_path(str(FOLDER/'shared_conveyor.xml'))
    with np.load(FOLDER/'motion.npz') as archive:
        states={k:archive[k] for k in ('time','qpos','rgba')}
    assert states['qpos'].shape==(len(states['time']),model.nq)
    assert np.all(np.diff(states['time'])>0) and np.isfinite(states['qpos']).all()
    if args.check:
        print(f"Replay checked: {len(states['time'])} samples, {model.nq} coordinates, {states['time'][-1]:.3f} simulated seconds")
        return
    from mujoco import viewer as mjviewer
    start=0 if args.full else max(0,args.start)
    end=states['time'][-1] if args.full else min(states['time'][-1],start+args.duration)
    if start>=end:parser.error('--start lies outside the recording')
    indices=np.flatnonzero((states['time']>=start)&(states['time']<=end))
    with mjviewer.launch_passive(model,data) as viewer:
        viewer.cam.lookat[:]=[1.55,-.12,.04];viewer.cam.distance=7.1;viewer.cam.azimuth=99;viewer.cam.elevation=-34
        viewer.opt.geomgroup[3]=0;viewer.opt.sitegroup[:]=0
        clock_start=time.perf_counter()
        for idx in indices:
            if not viewer.is_running():break
            target=float(states['time'][idx]-states['time'][indices[0]])
            delay=target-(time.perf_counter()-clock_start)
            if delay>0:time.sleep(delay)
            data.qpos[:]=states['qpos'][idx];data.time=float(states['time'][idx]);mujoco.mj_forward(model,data)
            for ball in range(15):
                name=f'ball_pool_geom_{ball:03d}'
                model.geom(name).rgba[:]=states['rgba'][idx,base.geom(name).id]
                if data.body(f'ball_pool_{ball:03d}').xpos[1]>1.6:model.geom(name).rgba[3]=0
            viewer.sync()

if __name__=='__main__':main()

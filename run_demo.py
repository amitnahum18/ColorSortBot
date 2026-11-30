"""Physical four-arm portfolio demo; --arms 2 retains the verified fallback."""
import argparse
import json
import threading
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms',type=int,choices=[2,3,4],default=4)
    p.add_argument('--seed',type=int,default=42727331)
    p.add_argument('--count',type=int,default=10)
    p.add_argument('--infinite',action='store_true',help='Ctrl+C requests graceful stop after active wave')
    display=p.add_mutually_exclusive_group()
    display.add_argument('--viewer',action='store_true')
    display.add_argument('--headless',action='store_true')
    p.add_argument('--record',action='store_true',help='Record at most first 20 simulation seconds')
    p.add_argument('--output',type=Path,default=Path('results/final/demo_run'))
    a=p.parse_args()
    if a.count < 1: p.error('--count must be positive')
    import signal
    import task4f27b as backend
    if a.arms>2:
        from task_final_multi import setup
        backend=setup(a.arms,'existing')
    from task4f27c import H264Capture
    backend.OUT=a.output.resolve(); backend.OUT.mkdir(parents=True,exist_ok=True)
    stop=threading.Event()
    signal.signal(signal.SIGINT,lambda *_:stop.set())
    capture=None
    if a.record and a.arms>2:
        from task_final_multi import Recorder
        capture=Recorder(backend.OUT,a.arms)
    elif a.record:
        capture=H264Capture(backend.OUT/'demo_excerpt.mp4',20.)
    viewer=[None]
    def frame(sim,states):
        if a.viewer:
            if viewer[0] is None:
                import mujoco.viewer
                viewer[0]=mujoco.viewer.launch_passive(sim.model,sim.data)
            if viewer[0].is_running(): viewer[0].sync()
            else: stop.set()
        if capture: capture(sim,states)
    try:
        result=backend.run_integrated(count=None if a.infinite else a.count,pool_size=8,
            seed=a.seed,drain_after_placement=True,run_id='demo',stop_event=stop,
            frame_callback=frame if a.viewer or capture else None)
        backend.save_integrated(result,a.count if not a.infinite else 'infinite')
        summary={k:v for k,v in result.items() if not k.endswith('_rows')}
        (backend.OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(summary,indent=2))
    finally:
        if capture: capture.close()
        if viewer[0]: viewer[0].close()

if __name__=='__main__': main()

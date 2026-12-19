"""Time a command on Jetson with wall and monotonic clocks. Never overwrite a run."""
import csv,json,os,sys,time,subprocess,signal
from datetime import datetime
from pathlib import Path
name,*cmd=sys.argv[1:]
out=Path(__file__).resolve().parent.parent/'raw'
out.mkdir(exist_ok=True)
def stamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')
def read(p):
    try: return int(Path(p).read_text())
    except (OSError,ValueError): return -1
def sample():
    d={x.split(':')[0]:int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()}
    kills=next(int(x.split()[1]) for x in Path('/proc/vmstat').read_text().splitlines() if x.startswith('oom_kill '))
    return [d['MemAvailable'],d['SwapTotal']-d['SwapFree'],d['SwapFree'],kills,read('/sys/class/thermal/thermal_zone8/temp'),read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'),read('/sys/class/devfreq/17000000.gpu/cur_freq')]
with (out/(name+'.log')).open('x') as log,(out/(name+'.csv')).open('x',buffering=1) as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('elapsed_s available_KiB swap_used_KiB swap_free_KiB oom_kill tj_mC cpu0_kHz gpu_Hz'.split())
    rec=dict(command=cmd,start=stamp(),cwd=Path.cwd().name,ready={},stop_reason='')
    w.writerow([0]+sample())
    t=time.monotonic()
    p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    while True:
        rc=p.poll()
        dt=round(time.monotonic()-t,4)
        m=sample()
        w.writerow([dt]+m)
        for target in ['llama-cli','llama-bench','llama-server']:
            if target not in rec['ready'] and os.access('build/bin/'+target,os.X_OK):rec['ready'][target]=dt
        if rc is not None:break
        if (m[0]<450*1024 and m[2]<800*1024) or m[4]>=90000 or dt>7200:
            rec['stop_reason']='low memory, temperature or time guard'
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(10)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
        try:p.wait(timeout=1)
        except subprocess.TimeoutExpired:pass
    rec.update(end=stamp(),elapsed_s=dt,exit=rc)
    (out/(name+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
    print(json.dumps(rec),flush=True)
    sys.exit(rc)

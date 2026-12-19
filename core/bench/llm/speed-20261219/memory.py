"""One bounded, swappable host allocation per trial. No system settings changed."""
import subprocess,time,sys
def snapshot():
    with open('/proc/meminfo') as f:
        info={r.split(':')[0]:int(r.split()[1])//1024 for r in f if r.startswith(('MemAvailable:','SwapFree:'))}
    print(time.monotonic(),info,flush=True)
    return info
target=int(sys.argv[1])
assert target in (5200,4900)
info=snapshot()
amount=info['MemAvailable']-target
if not (0<amount<=1300 and info['SwapFree']>2200):
    sys.exit('Insufficient headroom, skip')
buf=bytearray(amount*1024**2)
print('buffer MiB',amount,flush=True)
snapshot()
subprocess.run(['bash','mlc.sh','mlc-memory-'+str(target)],check=True,
               env={**__import__('os').environ,'CASES':'chat'})
snapshot()

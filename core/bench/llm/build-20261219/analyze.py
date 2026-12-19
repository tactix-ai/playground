"""Recalculate from recorded Jetson logs with Python 3.10+. Run inside or outside the bundle."""
import csv
import json
import re
import statistics as stats
from datetime import datetime
from pathlib import Path

base = Path(__file__).resolve().parent
raw = base / "raw"
def lines(name):
    return (raw/name).read_text(errors="replace")

def to_csv(name, columns, rows):
    with (base/name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)

def timed():
    result = []
    total = int(re.search(r"MemTotal:\s+(\d+)",lines("config/record.log"))[1])
    for key in ["main-unpack", "main-config", "main-tools", "main-all",
                "six-unpack", "six-config", "six-tools", "recovery", "cpu-continue",
                "full-unpack", "full-config", "full-build",
                "pinned-unpack","pinned-config","pinned-tools"]:
        if not (raw/(key + ".json")).exists():
            if key=="recovery": continue
            raise ValueError(f"Missing run: {key}")
        j = json.loads(lines(key + ".json"))
        with (raw/(key + ".csv")).open() as fd:
            ticks = list(csv.DictReader(fd))
        series = lambda name: [int(t[name]) for t in ticks]
        t = float(ticks[-1]["elapsed_s"])
        assert t==j["elapsed_s"]
        assert all(float(b["elapsed_s"])>=float(a["elapsed_s"]) for a,b in zip(ticks,ticks[1:]))
        assert abs((datetime.fromisoformat(j["end"])-datetime.fromisoformat(j["start"])).total_seconds()-t)<2
        avail = series("available_KiB")
        swap = series("swap_used_KiB")
        kills = series("oom_kill")
        row = (key,j["start"],j["end"],t,j["exit"],len(ticks),
               round(avail[0]/1024,2),round(min(avail)/1024,2),
               round(swap[0]/1024,2),round(max(swap)/1024,2),
               kills[-1]-kills[0],round(max(series("tj_mC"))/1000,2),
               min(series("cpu0_kHz")),max(series("cpu0_kHz")),
               min(series("gpu_Hz")),max(series("gpu_Hz")),round((total-min(avail))/1024,2))
        print(*row)
        result.append(row)
    assert result[2][4]==0 and result[3][4]==0
    to_csv("build.csv","stage start end seconds exit samples start_available_MiB min_available_MiB start_swap_MiB max_swap_MiB oom_kill_delta max_tj_C cpu0_min_kHz cpu0_max_kHz gpu_min_Hz gpu_max_Hz peak_total_minus_available_MiB",result)

def bench():
    records=[]
    for build in ["main","nov"]:
        for size in ["1.5b","3b","7b"]:
            key="inference/"+build+"-"+size
            assert "exit=0" in lines(key+".meta")
            trials=json.loads(lines(key+".out"))
            assert [(t['n_prompt'],t['n_gen']) for t in trials]==[(512,0),(0,128)]
            for t in trials:
                assert t['n_gpu_layers']==99 and len(t["samples_ns"])==3
                speeds=[(t["n_prompt"]+t["n_gen"])*1e9/ns for ns in t["samples_ns"]]
                avg=stats.mean(speeds)
                assert abs(avg-t["avg_ts"])<.001
                row=(build,size,"pp512" if t['n_prompt'] else "tg128",len(speeds),
                     round(avg,5),round(stats.stdev(speeds),5))
                print(*row)
                records.append(row)
    to_csv("bench.csv","build model test n mean_tok_s sd_tok_s",records)

def network():
    rows=[]
    for key in ["official","proxy","codeload","resume-official","resume-proxy","article","direct"]:
        s=lines("net/"+key+".log")
        http,n,t=re.findall(r"http=(\d+) bytes=(\d+) seconds=([\d.]+)",s)[-1]
        rc=int(re.search(r"curl_exit=(\d+)",s)[1])
        row=(key,rc,http,n,t)
        if key.startswith("resume"): assert "start_size=1048576" in s
        rows.append(row)
        print(*row)
    to_csv("network.csv","case curl_exit HTTP transfer_bytes transfer_s",rows)
    assert lines("net/trees.log").count('different paths 0 []')==2
    assert 'different paths 0 []' in lines("net/mirror-tree.log")

def matrix():
    rows=[]
    for kind in ["both86","real86","virtual86","real87","real89"]:
        info=[]
        for mode in ["compile","elf","ptx","run","nojit","forcejit"]:
            s=lines("matrix/"+kind+"-"+mode+".log")
            rc=int(re.search(r"^exit=(\d+)",s,re.M)[1])
            if mode=="compile": assert rc==0
            elif mode in ("elf","ptx"):
                info.append(int(bool(re.search(r"(?im)^(ELF|PTX) file\s+\d+",s))))
            else:
                assert (rc==0)==('answer=42' in s)
                info.append(rc)
        print(kind,*info)
        rows.append((kind,*info))
    to_csv("kernels.csv","binary cubin ptx exit exit_nojit exit_forcejit",rows)


def controls():
    rows=[]
    for kind in ["real87","real86","virtual86","both86","real89","virtual80","fallback"]:
        info=[]
        for mode in ["elf","ptx","run","nojit","forcejit"]:
            s=lines("cold/"+kind+"-"+mode+".log")
            rc=int(re.search(r"^exit=(\d+)",s,re.M)[1])
            if mode in ("elf","ptx"):
                arch=re.findall(r"\.sm_(\d+)\.(?:ptx|cubin)",s)
                info.append(" ".join(sorted(set(arch))) or "-")
            else:
                assert "CUDA_CACHE_DISABLE=1" in s
                err=re.search(r"cudaGetLastError\(\): .*\((209|223)\)",s)
                assert (rc==0 and 'answer=42' in s) or (rc==1 and err)
                info.append("ok" if rc==0 else err[1])
        print(kind,*info)
        rows.append([kind]+info)
    to_csv("cold.csv","binary cubin ptx run nojit forcejit",rows)

def events():
    rows=[]
    for name in sorted((raw/'inference').glob('*.meta')):
        s=name.read_text()
        counts=list(map(int,re.findall(r"oc3_event_cnt (\d+)",s)))
        assert len(counts)==2
        assert s.count("NV Power Mode: MAXN_SUPER")==2
        assert s.count("min_freq 1020000000")==2
        assert s.count("max_freq 1020000000")==2
        assert s.count("scaling_min_freq 1728000")==2
        assert s.count("scaling_max_freq 1728000")==2
        rc=int(re.search(r"^exit=(\d+)",s,re.M)[1])
        rows.append([name.stem,rc,*counts,counts[1]-counts[0]])
    to_csv("events.csv","run exit oc3_start oc3_end delta",rows)

if __name__=="__main__":
    network()
    timed()
    bench()
    matrix()
    controls()
    events()

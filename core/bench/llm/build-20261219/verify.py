"""Fail on missing evidence or a stale derived table. Python 3.10+ without -O."""
import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import analyze as a

base, raw, log = a.base, a.raw, a.lines
fixed = "5f490d7bfe78844e6390c869454c149fd7e003a8"
tagsha = "76572f95d0ce2b7603fe77d472d29f7df9f0f9c12ae126d8b167252212e8babe"

def includes(path, *needles):
    data = log(path)
    for needle in needles:
        assert needle in data, (path, needle)

def rows(file):
    with (base/file).open() as f:
        return list(csv.DictReader(f))

def sources():
    master, nov = rows("host-source.csv")
    assert master["commit"] == fixed
    for idx, ref in enumerate((master,nov)):
        name = ("dec", "nov")[idx]
        includes("net/trees.log", ref["sha256"], ref["commit"]+".tar.gz bytes "+ref["bytes"])
        includes("history/"+name+".log", ref["commit"])
    for path in ["net/article.log", "net/mirror-tree.log"]:
        includes(path,master["sha256"],fixed,master["bytes"])
    includes("net/article.log","curl_exit=0")
    includes("net/direct.log","curl_exit=92","CANCEL (err 8)","bytes=20936627")
    includes("net/clone.log","clone_exit=124")
    for endpoint in ["official","proxy"]:
        includes("net/resume-"+endpoint+".log","http=200 bytes=0","Cannot resume.","curl_exit=33","gzip_failed")
    includes("net/verified.log","source.tar.gz: OK",fixed)
    includes("net/refused.log","source.tar.gz: FAILED","partial_exit=1")
    includes("history/nov.log","23:36:18","00:12:30.","00:13:09.","00:23:12",
             "Targets after llama-cli:","Built target llama-app","Built target test-chat")
    includes("history/dec.log","21:02:34","21:41:29","EXIT=0",tagsha)
    for model in (base/"model.sha256").read_text().splitlines():
        digest, name = model.split()
        assert re.search("^"+digest+"  .*/"+re.escape(name)+"$",log("inference/evidence.log"),re.M)
    assert len((base/"model.sha256").read_text().splitlines())==4

def cli():
    includes("inference/devices.out","CUDA0: Orin")
    includes("inference/evidence.log","GGML_CUDA:BOOL=ON","=87","=Release",
             "libggml-cuda.so.0 =>","sm_87.cubin","sm_87.ptx")
    for sample in ["published","verbose"]:
        includes("inference/"+sample+".meta","exit=0")
        includes("inference/"+sample+".out","Generation:","Exiting...")
        for ext in ["out","err"]:
            assert "offloaded " not in log("inference/"+sample+"."+ext)
    for key in ["level4","level5","zero","none","hidden","complete"]:
        includes("layers/"+key+".meta","exit=0")
        includes("layers/"+key+".out","Generation:")
        if key=="hidden":
            includes("layers/hidden.err","no usable GPU found")
        else:
            n = "0" if key in {"none","zero"} else "37"
            includes("layers/"+key+".err", "offloaded "+n+"/37 layers to GPU")
    includes("layers/complete.meta","-n 64","--log-verbosity 4")
    includes("inference/missing-part.err","failed to load GGUF split from", "00002-of-00002.gguf")
    includes("inference/missing-part.meta","exit=1")
    includes("inference/original-bench.meta","-p 512 -n 128 -r 3 -ngl 99","exit=0")
    includes("inference/original-bench.out","438.93 ± 1.62","13.00 ± 0.02","CUDA")
    assert {r["run"]:r["delta"] for r in rows("events.csv") if int(r["delta"])} == {
        "original-bench":"37","main-7b":"12","nov-7b":"4"}
    for size in ("1.5b","3b","7b"):
        inputs=[]
        for tag in ["main","nov"]:
            for t in json.loads(log(f"inference/{tag}-{size}.out")):
                assert t["backends"]=="CUDA" and t["gpu_info"]=="Orin"
                inputs.append((t["model_filename"], t["n_threads"], t["n_batch"],t["n_ubatch"], t["type_k"],t["type_v"]))
        assert len(set(inputs)) == 1
    for out in ("main","nov"):
        assert sum(1 for r in rows("bench.csv") if r["build"]==out)==6

def matrix():
    includes("matrix/native.log","Unsupported gpu architecture 'compute_'","exit=1")
    includes("matrix/default.log","CMAKE_BUILD_TYPE=Release",
             "50-virtual;61-virtual;70-virtual;75-virtual;80-virtual;86-real;89-real;90-virtual","exit=0")
    includes("matrix/debug-flags.log","CMAKE_BUILD_TYPE:STRING=Debug","CXX_FLAGS = -g ")
    includes("matrix/configrelease.log","--config Release"," -g ","exit=0")
    for what,archs in {"build-acc-elf":[87],"build-acc-ptx":[87],
                       "default-acc-elf":[86,89],"default-acc-ptx":[50,61,70,75,80,90]}.items():
        assert [int(x) for x in re.findall(r"\.sm_(\d+)\.",log("matrix/"+what+".log"))]==archs
    includes("no-ui.log","LLAMA_USE_PREBUILT_UI:BOOL=OFF","Built target llama-ui-assets")
    assert "UI: downloading" not in log("no-ui.log")
    includes("main-tools.log","SSL connect error","Built target llama-cli","Built target llama-bench")
    includes("main-config.log","fatal: not a git repository","CUDA Toolkit found","Using CMAKE_CUDA_ARCHITECTURES=87")

def syntax():
    assert __debug__, "Run without -O"
    for script in sorted(base.rglob("*.py")):
        ast.parse(script.read_text())
    for script in sorted((base/"scripts").glob("*.sh")):
        subprocess.run(["bash","-n",str(script)],check=True)
    mf=base/"MANIFEST.sha256"
    if mf.exists():
        for row in mf.read_text().splitlines():
            sha,name=row.split("  ",1)
            assert hashlib.sha256((base/name).read_bytes()).hexdigest()==sha,name

def replay():
    with tempfile.TemporaryDirectory() as tmp:
        old=a.base
        try:
            a.base=Path(tmp)
            for fn in [a.network,a.timed,a.bench,a.matrix,a.controls,a.events]:
                fn()
            built=sorted(a.base.glob("*.csv"))
            assert len(built)==6
            for file in built:
                assert (base/file.name).read_bytes()==file.read_bytes(),file.name
        finally:
            a.base=old

def devices():
    includes("controls/deps.log","Unable to fetch some archives","exit=100")
    includes("controls/apt-plan.log","exit=0")
    includes("controls/apt-kept.log","0 upgraded, 0 newly installed","exit=0")
    assert log("controls/dpkg.log").count("install ok installed")==5
    includes("controls/hide-devices.log","(none)","exit=0")
    includes("controls/stop.log","exit=124","Terminated")
    includes("controls/cpu-bench.log","CPU","tg32","13.04 ± 0.09","exit=0")
    assert "libggml-cuda" not in log("controls/cpu-ldd.log")
    includes("test-list.log","Total Tests: 69")
    includes("ctest.log","test-quantize-fns","0 tests failed out of 1")
    includes("cold/native-cli.log","offloaded 37/37 layers to GPU","Generation:","exit=0")
    expected={
        "real87":("87","-","ok","ok","209"),
        "real86":("86","-","209","209","209"),
        "real89":("89","-","209","209","209"),
        "both86":("86","86","ok","223","ok"),
        "virtual80":("-","80","ok","223","ok"),
        "virtual86":("-","86","ok","223","ok"),
        "fallback":("86 89","50 61 70 75 80 90","ok","223","ok")
    }
    assert {r["binary"]:tuple(r[k] for k in ("cubin","ptx","run","nojit","forcejit"))
            for r in rows("cold.csv")}==expected

def builds():
    cgroup = rows("raw/pinned-memory.csv")
    stamps = [float(row["unix_s"]) for row in cgroup]
    assert len(stamps)==2352 and all(x < y for x,y in zip(stamps,stamps[1:]))
    peak = max(int(row["current_B"]) for row in cgroup)/2**20
    swap = max(int(row["swap_B"]) for row in cgroup)/2**20
    assert peak==3716.5 and round(swap,2)==7.50
    print("6 jobs, CMake 3.22.1, cgroup peaks (MiB)",peak,swap)
    times = rows("build.csv")
    assert all(datetime.fromisoformat(s["end"])<=datetime.fromisoformat(t["start"])
               for s,t in zip(times,times[1:]))
    if not (base/"MANIFEST.sha256").exists() and "/home/USER/" not in log("config/main.txt"):
        for path in (raw/"config").glob("*.txt"):
            includes("config/record.log",hashlib.sha256(path.read_bytes()).hexdigest())
    for key in ("main","six","pinned","full"):
        environment = key+"-env.log"
        includes(environment, fixed, "MAXN_SUPER", "1728000", "1020000000",
                 rows("host-source.csv")[0]["sha256"] if key=="full" else tagsha)
        cache = "config/"+key+".txt"
        includes(cache, "CMAKE_GENERATOR:INTERNAL=Unix Makefiles",
                 "GGML_CUDA:BOOL=ON", "CMAKE_BUILD_TYPE:STRING=Release",
                 "CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=87", "CMAKE_CUDA_COMPILER:STRING=/usr/local/cuda/bin/nvcc")
        if key=="six":
            includes(cache,"CMAKE_CACHE_MAJOR_VERSION:INTERNAL=4","CMAKE_CACHE_MINOR_VERSION:INTERNAL=2")
        else:
            includes(cache,"CMAKE_COMMAND:INTERNAL=/usr/bin/cmake","CMAKE_CACHE_MINOR_VERSION:INTERNAL=22")
        for stage in ["unpack","config","build" if key=="full" else "tools"]:
            record=json.loads(log(key+"-"+stage+".json"))
            assert not record["stop_reason"] and record["exit"]==0
        args=["cmake","--build","build","-j6" if key in ("pinned","six") else "-j4"]
        if key!="full":
            args+=["--target","llama-cli","llama-bench"]
        assert record["command"]==args
        if key in ("six","pinned"):
            includes(key+"-cgroup.log","oom 0","oom_kill 0")
            includes(key+"-devices.log","CUDA0: Orin")
            includes("parallel-driver.log" if key=="six" else "pinned-driver.log",
                     "memory.max\n5368709120", "memory.swap.max\n1572864000")
    includes("config/record.log","prefix_match resume-official.tar.gz","prefix_match resume-proxy.tar.gz")
    includes("full-check.log","CUDA0: Orin","offloaded 37/37 layers to GPU","Generation:")
    includes("full-driver.log","exit=0")
    includes("pinned-driver.log","exit=0","collect=0")
    includes("config/cpu.txt","GGML_CUDA:BOOL=OFF")
    includes("config/main.txt","GGML_CCACHE_FOUND-NOTFOUND")
    for r in rows("build.csv"):
        assert int(r["exit"])==0 and int(r["oom_kill_delta"])==0
        assert float(r["min_available_MiB"])>0 and int(r["samples"])>=2
    assert len(rows("build.csv"))==14

if __name__=="__main__":
    if not __debug__:
        sys.exit("Do not disable assertions")
    syntax()
    sources()
    cli()
    matrix()
    devices()
    builds()
    replay()
    print("Record checks and CSV replay passed.")

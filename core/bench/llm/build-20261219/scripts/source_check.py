"""Compare release or branch tarball members with an official commit archive, without extracting."""
import sys, tarfile, hashlib, json
from pathlib import Path
def describe(file):
    meta={}
    with tarfile.open(file,'r:gz') as f:
        for item in f:
            parts=item.name.split('/',1)
            if len(parts)==1: continue
            name=parts[1]
            assert name not in meta
            if item.isfile():
                data=hashlib.sha256(f.extractfile(item).read()).hexdigest()
            elif item.issym() or item.islnk():data=item.linkname
            elif item.isdir():continue
            else:raise ValueError(name)
            meta[name]=[item.type.decode(),item.mode,data]
        commit=f.pax_headers.get('comment')
    print(file.name,'bytes',file.stat().st_size,'sha256',hashlib.sha256(file.read_bytes()).hexdigest(),'commit',commit,'members',len(meta),'tree',hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest(),flush=True)
    return commit,meta
if __name__=='__main__':
    base=describe(Path(sys.argv[1]))
    for arg in sys.argv[2:]:
        c,table=describe(Path(arg))
        diff=sorted(k for k in base[1].keys() | table.keys() if base[1].get(k)!=table.get(k))
        print('different paths',len(diff),diff[:10])
        assert base[0] and c==base[0] and not diff

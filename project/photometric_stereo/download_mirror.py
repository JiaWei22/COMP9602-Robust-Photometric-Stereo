"""GPS-Net author's public DiLiGenT copy; pin commit, verify Git blob/LFS SHA."""
import concurrent.futures, hashlib, json, re, sys, time, urllib.request
from pathlib import Path
commit='1f459a6c0506b958edf85721c448b78ab24da4c1'
root=Path(sys.argv[1]); root.mkdir(parents=True,exist_ok=True)
tree=json.load(open(sys.argv[2]))
entries=[e for e in tree['tree'] if e['type']=='blob' and e['path'].startswith('diligent/pmsData/') and Path(e['path']).name!='normal.txt']
def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url,timeout=60) as f: return f.read()
        except Exception:
            if attempt==3: raise
            time.sleep(attempt+1)
def one(e):
    rel=e['path'].removeprefix('diligent/'); dest=root/rel
    raw=get(f'https://raw.githubusercontent.com/ZhuokunYao/GPS_NET/{commit}/{e["path"]}')
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==e['sha']
    if raw.startswith(b'version https://git-lfs.github.com/spec/v1'):
        sha=re.search(rb'oid sha256:([a-f0-9]+)',raw).group(1).decode()
        size=int(re.search(rb'size (\d+)',raw).group(1))
        blob=get(f'https://media.githubusercontent.com/media/ZhuokunYao/GPS_NET/{commit}/{e["path"]}')
        assert len(blob)==size and hashlib.sha256(blob).hexdigest()==sha
    else: blob=raw; sha=hashlib.sha256(blob).hexdigest()
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): assert hashlib.sha256(dest.read_bytes()).hexdigest()==sha
    else: dest.write_bytes(blob)
    return {'path':rel,'sha256':sha,'bytes':len(blob),'git_blob':e['sha']}
manifest=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    for record in pool.map(one,entries):
        manifest.append(record)
        if len(manifest)%50==0: print(f'{len(manifest)}/{len(entries)} files verified',flush=True)
(root/'source_manifest.json').write_text(json.dumps({'source':'https://github.com/ZhuokunYao/GPS_NET','commit':commit,'note':'Author-maintained research repository mirror; official zip quota exceeded; byte equivalence to official zip has not been established','files':manifest},indent=2))
print('DOWNLOAD COMPLETE',len(manifest),flush=True)

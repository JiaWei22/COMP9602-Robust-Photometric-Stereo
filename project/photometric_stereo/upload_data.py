import concurrent.futures, subprocess, time
from pathlib import Path
root=Path(__file__).resolve().parent/'data/gpsnet_mirror'
key='/Users/jiaweiwang/.ssh/KeyPair-34eb.pem'; host='root@115.175.26.32'
def upload(folder):
    start=time.time()
    # Unique folders, no preexisting outputs, no deletion or replacement.
    pack=subprocess.Popen(['tar','--no-xattrs','-cf','-','-C',str(root/'pmsData'),folder],stdout=subprocess.PIPE,env={**__import__('os').environ,'COPYFILE_DISABLE':'1'})
    send=subprocess.run(['ssh','-i',key,host,f'test ! -e /data/comp9602_ps_20261017/data/pmsData/{folder} && tar --keep-old-files -xf - -C /data/comp9602_ps_20261017/data/pmsData'],stdin=pack.stdout)
    pack.stdout.close(); assert pack.wait()==0 and send.returncode==0,folder
    print(folder,'uploaded',round(time.time()-start,1),'seconds',flush=True)
folders=sorted(p.name for p in (root/'pmsData').iterdir() if p.is_dir() and p.name!='ballPNG')
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(upload,folders))
for extra in sorted((root/'pmsData').iterdir()):
    if extra.is_file(): subprocess.run(['scp','-i',key,str(extra),host+':/data/comp9602_ps_20261017/data/pmsData/'],check=True)
subprocess.run(['scp','-i',key,str(root/'source_manifest.json'),host+':/data/comp9602_ps_20261017/data/source_manifest.json'],check=True)
print('OTHER OBJECT UPLOADS COMPLETE',flush=True)

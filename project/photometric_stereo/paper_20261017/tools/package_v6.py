"""Refresh a source archive from preserved baseline plus explicitly named v6 assets."""
from pathlib import Path
import zipfile, hashlib, json, shutil
P=Path(__file__).resolve().parents[1]; R=P.parent
archive=P/'COMP9602_Source.zip'
with zipfile.ZipFile(archive) as z: payload={n:z.read(n) for n in z.namelist() if n!='MANIFEST_SHA256.json'}
for f in ['main.tex','tables/main_results.tex','make_qualitative_v6.py','make_comparison_v6.py','tools/package_v6.py']:
 payload['paper_20261017/'+f]=(P/f).read_bytes()
payload['README.html']=(P/'README.html').read_bytes().replace(b'../ITERATION_V6_REPORT_20261020.html',b'ITERATION_V6_REPORT_20261020.html')
for f in ['ITERATION_V6_REPORT_20261020.html','REVISION_RESULTS_REPORT_20261020.html','results/revision_v6_reference_audit_20261020.json']:
 payload[f]=(R/f).read_bytes()
for folder in ['release_v6_20261020','results/revision_v6_bundle_20261020','results/revision_v6_analysis_20261020','paper_20261017/figures/revision_v6_20261020','paper_20261017/figures/revision_v6_controlled_20261020']:
 for f in (R/folder).rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':payload[str(f.relative_to(R))]=f.read_bytes()
for obj in ['bearPNG','cowPNG','harvestPNG']:
 for method in ['l2','l1','huber']:
  f=R/f'results/revision_v5_20261020/timing/{obj}_r0_{method}.npz';payload[str(f.relative_to(R))]=f.read_bytes()
shutil.copy2(P/'main.pdf',P/'output/pdf/COMP9602_Robust_Photometric_Stereo.pdf')
payload['paper_20261017/output/pdf/COMP9602_Robust_Photometric_Stereo.pdf']=(P/'main.pdf').read_bytes()
# Archive-local navigation: a ZIP cannot contain itself, and historical review
# notes remain workspace audit material rather than reproducibility payload.
import re
for name in ['REVISION_RESULTS_REPORT_20261020.html','ITERATION_V6_REPORT_20261020.html']:
 text=payload[name].decode('utf-8')
 text=re.sub(r'<a href="paper_20261017/COMP9602_Source\.zip">.*?</a>', 'Source archive (this package)', text)
 payload[name]=text.encode('utf-8')
for name in list(payload):
 if name.startswith('theory_audit_20261017/') and name.endswith('.html'):
  text=payload[name].decode('utf-8')
  text=re.sub(r'<a href="[^"\n]*round-00-mode-c/technical-fresh-review\.md">(.*?)</a>', r'\1 (workspace audit; not bundled)',text)
  payload[name]=text.encode('utf-8')

manifest={n:hashlib.sha256(b).hexdigest() for n,b in payload.items()}
payload['MANIFEST_SHA256.json']=json.dumps(manifest,indent=2).encode()
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for n,b in sorted(payload.items()):z.writestr(n,b)
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 assert set(manifest)==set(z.namelist())-{'MANIFEST_SHA256.json'}
 assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
 assert z.read('paper_20261017/main.tex')==(P/'main.tex').read_bytes()
report={'entries':len(payload),'verified_payloads':len(manifest),'crc_pass':True,'source_matches':True,'pdf_sha256':hashlib.sha256((P/'main.pdf').read_bytes()).hexdigest(),'zip_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'zip_bytes':archive.stat().st_size}
(P/'.paper-review/audit/v6-delivery-verification-20261020.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

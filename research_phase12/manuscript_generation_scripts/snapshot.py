from pathlib import Path
from hashlib import file_digest
import csv,json,zipfile
R=Path(__file__).resolve().parents[1]; W=R.parent; E=R/'frozen_evidence'
def sha(p):
    with p.open('rb') as f:return file_digest(f,'sha256').hexdigest()
with (R/'CLAIMS_EVIDENCE_MAPPING.csv').open(encoding='utf-8',newline='') as f:
    pathset={x[k] for x in csv.DictReader(f) for k in ('primary_artifact','configuration')
             if x[k].startswith('research_') and not x[k].startswith(('research_phase11/','research_phase12/'))}
for phase in ('research_phase8b','research_phase8c','research_phase9','research_phase10'):
    p=W/phase
    for sub in ('configs','results'):
        for x in (p/sub).glob('*.json'):
            pathset.add(x.relative_to(W).as_posix())
for path in ('research_audit/reports/ORIGINAL_RESEARCH_SUMMARY.md','research_audit/manifests/release_exact_summary.json',
             'research_audit/manifests/release_near_summary.json','research_phase4/reports/MASTER_PHASE4_REPORT.md',
             'research_phase5/reports/MASTER_PHASE5_REPORT.md','research_phase6/reports/EXECUTIVE_SUMMARY_FOR_CHATGPT.md',
             'research_phase7/MASTER_PHASE7_REPORT.md','research_phase8a_addendum/MASTER_PHASE8A_ADDENDUM.md',
             'research_phase10/RESEARCH_NOVELTY_VERIFICATION.md'):
    pathset.add(path)
entries={x:sha(W/x) for x in sorted(pathset)}
with zipfile.ZipFile(E/'historical_evidence_and_training_histories.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in entries:z.write(W/path,path)
(E/'historical_sha256.json').write_text(json.dumps(entries,indent=2),encoding='utf-8')
index={}
for directory in W.iterdir():
    if not directory.is_dir() or not directory.name.startswith('research_') or directory==R:continue
    dirs=(directory/'configs',directory/'results',directory/'reports',directory/'scripts',directory/'manifests')
    entries2=[x for x in directory.glob('*.md') if x.is_file()]
    entries2.extend(x for d in dirs if d.is_dir() for x in d.iterdir() if x.is_file() and x.suffix in ('.md','.json','.py','.csv','.gz'))
    index[directory.name]=dict(inventoried_files=len(entries2),historical_items_packaged=sum(v.startswith(directory.name+'/') for v in entries))
(E/'workspace_evidence_index.json').write_text(json.dumps(index,indent=2),encoding='utf-8')
print('Packaged historical evidence:',len(entries),'artifacts')

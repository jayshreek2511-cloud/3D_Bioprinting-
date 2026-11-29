from pathlib import Path
import tempfile,zipfile,subprocess,sys,hashlib,json,shutil
r=Path(__file__).resolve().parents[1]; w=r.parent; p=w/'research_phase11'
bundle=p if (p/'research_phase11_share.zip').exists() else r/'frozen_evidence'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with tempfile.TemporaryDirectory(prefix='phase12_replay_') as d:
    q=Path(d)/'research_phase11'
    archive=bundle/'research_phase11_share.zip'
    if archive.is_file():
        assert sha(archive)==(bundle/'research_phase11_share.sha256').read_text().split()[0]
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(d)
    else:
        shutil.copytree(p,q)
    for row in (q/'FINAL_RESULTS_SHA256.txt').read_text().splitlines():
        digest,path=row.split('  ',1); assert sha(q/path)==digest,path
    assert sha(q/'FINAL_TEST_LOCK.json')==(q/'FINAL_TEST_LOCK.sha256').read_text().split()[0]
    files=('classification.json','statistics.json','reliability.json')
    expected={name:sha(q/'results'/name) for name in files}
    subprocess.run([sys.executable,'-B',str(q/'research_code/analysis.py')],check=True)
    assert all(sha(q/'results'/name)==expected[name] for name in files)
    receipt={name:sha(q/'results'/name) for name in files}
(r/'verification/archive_replay.json').write_text(json.dumps(receipt,indent=2))
print(receipt)

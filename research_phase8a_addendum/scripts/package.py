"""Verify deliverables and create a lightweight share package."""
from collections import Counter
import csv
import json
from pathlib import Path
import zipfile

R=Path(__file__).resolve().parents[1]
def table(p):
    with (R/p).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def main():
    reports=sorted(R.glob('*.md'))
    assert len(reports)==8 and all(p.stat().st_size for p in reports)
    roster=table('manifests/provisional_cohorts.csv')
    assert len(roster)==len({r['image_id'] for r in roster})==15200
    assert Counter(r['partition'] for r in roster)==dict(fit=12000,evaluation=2000,validation=600,calibration=600)
    assert all('/train/' in r['relative_path'] for r in roster)
    for seed in ('82001','82002','82003'):
        subset=[r for r in roster if r['training_subset_seed']==seed and int(r['rank'])<=2000]
        assert len(subset)==2000 and Counter(r['domain'] for r in subset)==dict(real=1000,synthetic=1000)
    sensitivity=table('results/overlap_sensitivity.csv')
    assert len(sensitivity)==30 and all(int(r['min_dhash_distance'])>=4 for r in sensitivity)
    s=json.loads((R/'results/feasibility.json').read_text())
    assert s['reserved_test_images_opened']==s['training_runs']==0
    files=reports+sorted(R.glob('scripts/*'))+sorted(R.glob('manifests/*.csv'))+sorted(R.glob('results/*'))
    out=R/'research_phase8a_addendum_share.zip'
    tmp=out.with_suffix('.assembling')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:
            assert f.suffix in ('.md','.py','.csv','.json')
            z.write(f,Path('research_phase8a_addendum')/f.relative_to(R))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
    tmp.replace(out)
    print(f'Verified {len(reports)} reports, {len(roster)} unique files and {len(sensitivity)} separation checks.')
    print(f'{out.name} contains {len(files)} entries, {out.stat().st_size:,} bytes.')

if __name__=='__main__':
    main()

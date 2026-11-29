"""Check the existing blind review sheets for actual input."""
import csv,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
annotations=R.parent/'research_pilots'/'annotations'
reports={}
for name in ('independent_A','independent_B'):
    with (annotations/(name+'.csv')).open() as f:
        rows=list(csv.DictReader(f))
    filled=[r for r in rows if any(v and v.strip() for k,v in r.items() if k!='blind_id')]
    reports[name]=dict(cases=len(rows),nonempty=len(filled))
reports['status']='pending independent human input' if any(r['nonempty']==0 for r in reports.values()) else 'human data present; validate'
(R/'manifests/reviewer_status.json').write_text(json.dumps(reports,indent=2))
print(reports)

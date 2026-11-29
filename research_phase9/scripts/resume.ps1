$env:PYTHONDONTWRITEBYTECODE='1'
foreach($n in @('10000','25000','4000')){
 python research_phase9/scripts/train9.py scale $n *> "research_phase9/logs/resume_scale_$n.log"
 if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
}
python research_phase9/scripts/train9.py source *> research_phase9/logs/resume_source.log
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
pwsh -NoProfile -File research_phase9/scripts/finalize.ps1

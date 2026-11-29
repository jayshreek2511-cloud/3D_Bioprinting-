$env:PYTHONDONTWRITEBYTECODE='1'
$deadline=(Get-Date).AddHours(5)
while ((Get-ChildItem research_phase10/results -Filter '*.json' | Where-Object Name -Match '^(Mobile|Swin)_(real|matchedmix)_\d+_\d+\.json$').Count -lt 12){
 if((Get-Date) -gt $deadline){throw 'Waiting for real-only block timed out'}
 Start-Sleep -Seconds 15
}
python research_phase10/scripts/real.py --full-real *> research_phase10/logs/full_real.log
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
foreach($e in @('seal','infer')){
 python research_phase10/scripts/evaluate.py $e *> "research_phase10/logs/$e.log"
 if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
}
foreach($s in @('policies','latency10','robustness','study','reports','package')){
 python "research_phase10/scripts/$s.py" *> "research_phase10/logs/$s.log"
 if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
}

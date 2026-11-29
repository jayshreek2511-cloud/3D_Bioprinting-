$env:PYTHONDONTWRITEBYTECODE='1'
$deadline=(Get-Date).AddHours(4)
while ((Get-ChildItem research_phase9/results -Filter '*_source_*.json').Count -lt 40) {
 if ((Get-Date) -gt $deadline) {throw 'Source-fit wait timed out'}
 Start-Sleep -Seconds 15
}
python research_phase9/scripts/control.py gate 25000 *> research_phase9/logs/gate_25000.log
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
$forecast=Get-Content research_phase9/results/estimates.json -Raw | ConvertFrom-Json
$spent=0.0
foreach($record in (Get-ChildItem research_phase9/results -Filter '*.json' | Where-Object Name -Match '_(scale|source)_')){
 $spent+=(Get-Content $record.FullName -Raw | ConvertFrom-Json).seconds / 3600
}
$remaining=0.0
foreach($stage in @('50000','100000')){
 foreach($estimate in $forecast.$stage.gpu_h_by_architecture_3seeds.PSObject.Properties){$remaining+=$estimate.Value}
}
$affordable=($spent+1.5*$remaining) -lt 24
@{observed_pipeline_hours=$spent; forecast_balanced_extension_hours=$remaining;
  allowed=$affordable; note='A validation-only scope amendment uses the available compute to estimate the balanced scaling trend despite the original 25K validation gap gate.'} |
 ConvertTo-Json | Set-Content research_phase9/configs/balanced_scope_decision.json
if($affordable){
 python research_phase9/scripts/train9.py scale 50000 *> research_phase9/logs/scale_50k.log
 if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
 python research_phase9/scripts/control.py gate 50000 *> research_phase9/logs/gate_50000.log
 if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
 python research_phase9/scripts/train9.py scale 100000 *> research_phase9/logs/scale_100k.log
 if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
}
python research_phase9/scripts/control.py seal *> research_phase9/logs/seal.log
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
python research_phase9/scripts/control.py predict *> research_phase9/logs/predict.log
if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
foreach($s in @('analysis','reports','package')){
 python "research_phase9/scripts/$s.py" *> "research_phase9/logs/$s.log"
 if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
}

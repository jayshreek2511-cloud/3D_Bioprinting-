param([ValidateSet('smoke','extended','transition','eevee','infill','controls')][string]$Run='smoke',[string]$BlenderPath='C:/Program Files/Blender Foundation/Blender 5.2/blender.exe')
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$env:PILOT_RUN = $Run
$env:BLENDER_USER_RESOURCES = Join-Path $root 'simulation/blender_user'
$blender = $BlenderPath
$arguments = @('-b', ('"' + (Join-Path $root 'simulation/working.blend') + '"'), '--disable-autoexec','--python-exit-code','1','--python',('"' + (Join-Path $PSScriptRoot 'blender_pilot.py') + '"'))
$process = Start-Process -FilePath $blender -ArgumentList $arguments -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root "logs/${Run}_stdout.log") -RedirectStandardError (Join-Path $root "logs/${Run}_stderr.log")
$peak = 0
$clock = [Diagnostics.Stopwatch]::StartNew()
while (!$process.HasExited) {
    $process.Refresh()
    $peak = [Math]::Max($peak,$process.PeakWorkingSet64)
    Start-Sleep -Milliseconds 100
}
@{run=$Run; exit_code=$process.ExitCode; seconds=$clock.Elapsed.TotalSeconds; peak_working_set_observed_bytes=$peak} | ConvertTo-Json | Set-Content (Join-Path $root "manifests/${Run}_process.json")
exit $process.ExitCode

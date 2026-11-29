param([ValidateSet('straight','arc','parallel_tight','parallel_wide')][string]$Family,[ValidateSet('smoke','full','appearance')][string]$Mode='smoke')
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$env:PHASE4_PATH=$Family
$env:PHASE4_MODE=$Mode
$env:BLENDER_USER_RESOURCES=Join-Path $root 'simulation/blender_user'
& 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe' -b (Join-Path $root 'simulation/working.blend') --disable-autoexec --python-exit-code 1 --python (Join-Path $PSScriptRoot 'new_holdouts.py') *> (Join-Path $root "logs/blender_${Family}_${Mode}.log")
exit $LASTEXITCODE



param([ValidateSet('A','B','C')][string]$Config, [ValidateSet('steady','step','visibility','visibilityv2','visibilityv3')][string]$Suite='steady')
$root=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$env:TRIAL_CONFIGURATION=$Config
$env:TRIAL_SUITE=$Suite
$env:BLENDER_USER_RESOURCES=Join-Path $root 'simulation/blender_user'
& 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe' -b (Join-Path $root 'simulation/working.blend') --disable-autoexec --python-exit-code 1 --python (Join-Path $PSScriptRoot 'simulation.py') *> (Join-Path $root "logs/blender_${Config}_${Suite}.log")
exit $LASTEXITCODE




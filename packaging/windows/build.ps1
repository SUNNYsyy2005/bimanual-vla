$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot/../..")
if (-not $env:CONDA_PREFIX) { throw "Activate the Windows build Conda environment first." }
$python = Join-Path $env:CONDA_PREFIX "python.exe"
& $python packaging/windows/notices.py
if ($LASTEXITCODE -ne 0) { throw "Could not gather license notices." }
& $python -m PyInstaller --noconfirm --clean --onefile --windowed --noupx --add-data "build/viewer-notices:licenses" --paths . --name Bimanual-VLA-Viewer packaging/windows/viewer.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }
$exe = Resolve-Path "dist/Bimanual-VLA-Viewer.exe"
$process = Start-Process -FilePath $exe.Path -ArgumentList "--self-test" -PassThru
if (-not $process.WaitForExit(90000)) {
    Stop-Process -Id $process.Id -ErrorAction SilentlyContinue
    throw "Packaged viewer self-test timed out."
}
if ($process.ExitCode -ne 0) { throw "Packaged viewer self-test failed." }
$hash = (Get-FileHash $exe.Path -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -Path "dist/SHA256SUMS.txt" -Value "$hash  Bimanual-VLA-Viewer.exe" -Encoding ascii

[CmdletBinding()]
param(
    [string]$HostAddress = "127.0.0.1",
    [int]$Port = 7860,
    [string]$BundlePath = "outputs/academic_map_bundle.json"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$AcademicRoot = Join-Path $ProjectRoot "AcademicMap"
$Python = Join-Path $ProjectRoot ".venv-v2\Scripts\python.exe"
$PidFile = Join-Path $ProjectRoot ".academicmap-v2-$Port.pid"
$LogFile = Join-Path $ProjectRoot ".academicmap-v2-$Port.log"
$ErrorLogFile = Join-Path $ProjectRoot ".academicmap-v2-$Port.error.log"
if (-not (Test-Path -LiteralPath $Python)) { throw "Missing .venv-v2. Run: py -m venv .venv-v2; .venv-v2\Scripts\python -m pip install -r AcademicMap\requirements.txt" }
& $Python -c "import flask, yaml, igraph, leidenalg" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "V2 dependencies are incomplete. Install AcademicMap\requirements.txt." }
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Port $Port is already in use." }
if (Test-Path -LiteralPath $PidFile) { throw "PID file already exists: $PidFile. Run stop_academic_map_v2.ps1 first." }
$Arguments = @("-m", "src.web_app", "--host", $HostAddress, "--port", "$Port", "--bundle-path", $BundlePath )
$Process = Start-Process -FilePath $Python -ArgumentList $Arguments -WorkingDirectory $AcademicRoot -RedirectStandardOutput $LogFile -RedirectStandardError $ErrorLogFile -WindowStyle Hidden -PassThru
Set-Content -LiteralPath $PidFile -Value $Process.Id -Encoding ascii
$Url = "http://$($HostAddress):$Port/api/results"
for ($Attempt = 0; $Attempt -lt 30; $Attempt++) {
    if ($Process.HasExited) { Remove-Item -LiteralPath $PidFile -ErrorAction SilentlyContinue; throw "AcademicMap V2 exited during startup. See $LogFile" }
    try { if ((Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2).StatusCode -eq 200) { Write-Output "ACADEMICMAP_V2_URL=http://$($HostAddress):$Port"; exit 0 } } catch { Start-Sleep -Seconds 1 }
}
Stop-Process -Id $Process.Id -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $PidFile -ErrorAction SilentlyContinue
throw "AcademicMap V2 did not become ready within 30 seconds. See $LogFile"

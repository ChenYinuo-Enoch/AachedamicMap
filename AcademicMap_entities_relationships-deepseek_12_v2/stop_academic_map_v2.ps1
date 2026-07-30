[CmdletBinding()]
param([int]$Port = 7860)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $ProjectRoot ".academicmap-v2-$Port.pid"
if (-not (Test-Path -LiteralPath $PidFile)) { Write-Output "AcademicMap V2 is not running on port $Port."; exit 0 }
$PidValue = [int](Get-Content -LiteralPath $PidFile -Raw)
$ProcessInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $PidValue" -ErrorAction SilentlyContinue
$ExpectedRoot = [Regex]::Escape($ProjectRoot)
if (-not $ProcessInfo -or $ProcessInfo.CommandLine -notmatch "src.web_app" -or $ProcessInfo.CommandLine -notmatch "--port\s+$Port(?:\s|$)" -or $ProcessInfo.CommandLine -notmatch $ExpectedRoot) { throw "PID $PidValue does not match this V2 web process; refusing to stop it." }
Stop-Process -Id $PidValue
Remove-Item -LiteralPath $PidFile
Write-Output "ACADEMICMAP_V2_STOPPED_PID=$PidValue"

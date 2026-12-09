param()

$ErrorActionPreference = 'Continue'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$StateRoot = Join-Path $env:LOCALAPPDATA 'ContextIQ'
$StatePath = Join-Path $StateRoot 'launcher-state.json'
if (-not (Test-Path -LiteralPath $StatePath)) {
    Write-Host 'No launcher-owned ContextIQ processes are recorded. Existing/shared services were left untouched.'
    exit 0
}

try { $state=Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json }
catch { Write-Warning 'Launcher ownership state is unreadable. No processes were stopped.'; exit 1 }
$hasWorker=@($state.services | Where-Object { $_.kind -eq 'backend-worker' }).Count -gt 0
if (-not $hasWorker) {
    # Older Windows venv launch records may contain the python.exe launcher PID while Uvicorn
    # serves from its child interpreter. Recover that child only when its PID is in the launch
    # log, is the loopback listener on the exact recorded port, and started with the launcher.
    foreach($backendRecord in @($state.services | Where-Object { $_.kind -eq 'backend' -and $_.projectRoot -eq $ProjectRoot })) {
        $port=[int]$backendRecord.port
        $log=Join-Path (Join-Path $StateRoot 'logs') ("backend_{0}.err.log" -f $port)
        if (-not (Test-Path $log)) { continue }
        $match=Select-String -LiteralPath $log -Pattern 'Started server process \[(\d+)\]' | Select-Object -Last 1
        if (-not $match) { continue }
        $workerPid=[int]$match.Matches[0].Groups[1].Value
        if ($workerPid -eq [int]$backendRecord.pid) { continue }
        $listenerText=(& netstat -ano 2>$null | Out-String)
        if ($listenerText -notmatch ("127\.0\.0\.1:{0}\s+0\.0\.0\.0:0\s+LISTENING\s+{1}(\s|$)" -f $port,$workerPid)) { continue }
        try {
            $worker=Get-Process -Id $workerPid -ErrorAction Stop
            $parent=Get-Process -Id ([int]$backendRecord.pid) -ErrorAction Stop
            $delta=[math]::Abs(($worker.StartTime-$parent.StartTime).TotalSeconds)
            if ($worker.ProcessName -ne 'python' -or $delta -gt 30) { continue }
            $state.services=@($state.services)+@([pscustomobject]@{key="backend-worker:$port";kind='backend-worker';pid=$worker.Id;port=$port;executable=$worker.Path;startTicks=[string]$worker.StartTime.ToUniversalTime().Ticks;projectRoot=$ProjectRoot})
            Write-Host ("Recovered exact Uvicorn worker ownership for loopback port {0}." -f $port)
        } catch {}
    }
}
$remaining=[System.Collections.Generic.List[object]]::new()
$orderedServices=@($state.services | Sort-Object @{Expression={if ($_.kind -eq 'backend-worker') {0} else {1}}})
foreach($record in $orderedServices) {
    if ([string]$record.projectRoot -ne $ProjectRoot) { $remaining.Add($record); continue }
    try { $process=Get-Process -Id ([int]$record.pid) -ErrorAction Stop }
    catch { Write-Host ("Already stopped/stale: {0} (PID {1})" -f $record.kind,$record.pid); continue }

    $identityMatches=$false
    try {
        $actualPath=$process.Path
        $actualTicks=[string]$process.StartTime.ToUniversalTime().Ticks
        $expectedTicks=[string]$record.startTicks
        $timeMatches=($actualTicks -eq $expectedTicks)
        if (-not $timeMatches -and $record.startTicks -isnot [string]) {
            $timeMatches=([math]::Abs([double]$actualTicks-[double]$record.startTicks) -le 1000000)
        }
        $identityMatches=([string]::Equals([System.IO.Path]::GetFullPath($actualPath),[System.IO.Path]::GetFullPath([string]$record.executable),[System.StringComparison]::OrdinalIgnoreCase) -and $timeMatches)
    } catch { $identityMatches=$false }
    if (-not $identityMatches) {
        Write-Warning ("PID {0} no longer matches the recorded executable/start time; left it untouched." -f $record.pid)
        continue
    }
    try {
        Stop-Process -Id ([int]$record.pid) -ErrorAction Stop
        $process.WaitForExit(10000) | Out-Null
        if (-not $process.HasExited) { Write-Warning ("Could not stop owned {0} PID {1}." -f $record.kind,$record.pid); $remaining.Add($record) }
        else { Write-Host ("Stopped launcher-owned {0} on port {1} (PID {2})." -f $record.kind,$record.port,$record.pid) }
    } catch {
        Write-Warning ("Failed to stop owned {0} PID {1}; no other processes were targeted." -f $record.kind,$record.pid)
        $remaining.Add($record)
    }
}
if ($remaining.Count -eq 0) {
    Remove-Item -LiteralPath $StatePath -Force -ErrorAction SilentlyContinue
    Write-Host 'Launcher ownership record cleared. Database, PDFs, extracted text, and model caches were untouched.'
} else {
    $state.services=@($remaining)
    $state | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $StatePath -Encoding UTF8
}

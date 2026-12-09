param(
    [ValidateSet('Development','Preview')][string]$Mode = 'Development',
    [ValidateRange(1024,65535)][int]$BackendPort = 8000,
    [ValidateRange(1024,65535)][int]$FrontendPort = $(if ($Mode -eq 'Preview') { 4173 } else { 5173 }),
    [switch]$NoBrowser,
    [switch]$NoOllamaStart
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$BackendRoot = Join-Path $ProjectRoot 'backend'
$Python = Join-Path $BackendRoot '.venv\Scripts\python.exe'
$Node = (Get-Command node.exe -ErrorAction Stop).Source
$Vite = Join-Path $ProjectRoot 'node_modules\vite\bin\vite.js'
$HealthUrl = "http://127.0.0.1:$BackendPort/api/health"
$FrontendUrl = "http://127.0.0.1:$FrontendPort/"
$LocalStateRoot = Join-Path $env:LOCALAPPDATA 'ContextIQ'
$StatePath = Join-Path $LocalStateRoot 'launcher-state.json'
$LockPath = Join-Path $LocalStateRoot 'launcher.lock'
$LogRoot = Join-Path $LocalStateRoot 'logs'

New-Item -ItemType Directory -Path $LocalStateRoot,$LogRoot -Force | Out-Null
$lockStream = $null
try { $lockStream = [System.IO.File]::Open($LockPath,[System.IO.FileMode]::CreateNew,[System.IO.FileAccess]::Write,[System.IO.FileShare]::None) }
catch { throw 'Another ContextIQ launcher may be starting. If no launch is active, remove the stale launcher.lock in your LocalAppData\ContextIQ folder.' }

function Test-PortOpen([int]$Port) {
    $client=[System.Net.Sockets.TcpClient]::new()
    try {$a=$client.BeginConnect([System.Net.IPAddress]::Loopback,$Port,$null,$null); if(-not $a.AsyncWaitHandle.WaitOne(250)){return $false}; $client.EndConnect($a); return $true}
    catch{return $false} finally{$client.Dispose()}
}
function Get-HealthyBackend {
    try {
        $r=Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
        if ($r.application -eq 'ContextIQ' -and $r.status -eq 'healthy' -and $r.database -eq 'connected') { return $true }
    } catch {}
    return $false
}
function Get-HealthyFrontend {
    try {
        $r=Invoke-WebRequest -Uri $FrontendUrl -UseBasicParsing -TimeoutSec 3
        if ($r.StatusCode -eq 200 -and $r.Content -match 'ContextIQ' -and $r.Content -match 'id="root"') { return $true }
    } catch {}
    return $false
}
function Save-State($State) {
    $temp="$StatePath.tmp"
    $State | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $temp -Encoding UTF8
    Move-Item -LiteralPath $temp -Destination $StatePath -Force
}
function Add-OwnedProcess([string]$Key,[System.Diagnostics.Process]$Process,[string]$Kind,[int]$Port,[string]$Exe) {
    $Process.Refresh()
    $record=[pscustomobject]@{
        key=$Key; kind=$Kind; pid=$Process.Id; port=$Port; executable=$Exe
        startTicks=[string]$Process.StartTime.ToUniversalTime().Ticks; projectRoot=$ProjectRoot
    }
    $State.services=@($State.services | Where-Object { $_.key -ne $Key }) + @($record)
    Save-State $State
}
function Wait-Ready([scriptblock]$Probe,[string]$Name,[System.Diagnostics.Process]$Process,[int]$Seconds=60) {
    for($i=0;$i -lt $Seconds;$i++) {
        if (& $Probe) { return }
        if ($Process.HasExited) { throw "$Name exited during startup (exit code $($Process.ExitCode)). Check its local log in $LogRoot." }
        Start-Sleep -Seconds 1
    }
    throw "$Name did not become ready within $Seconds seconds. Check its local log in $LogRoot."
}
function Start-OwnedProcess([string]$Key,[string]$Kind,[string]$File,[string[]]$Arguments,[string]$WorkingDirectory,[int]$Port) {
    $safeKey=$Key -replace '[^a-zA-Z0-9_-]','_'
    $stdout=Join-Path $LogRoot "$safeKey.out.log"; $stderr=Join-Path $LogRoot "$safeKey.err.log"
    $p=Start-Process -FilePath $File -ArgumentList $Arguments -WorkingDirectory $WorkingDirectory -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    Add-OwnedProcess $Key $p $Kind $Port $File
    return $p
}

try {
    if ($BackendPort -eq $FrontendPort -or $BackendPort -eq 11434 -or $FrontendPort -eq 11434) { throw 'Backend, frontend, and Ollama ports must be distinct.' }
    if (-not (Test-Path $Python) -or -not (Test-Path $Vite)) { throw 'Dependencies are missing. Run scripts/setup_contextiq.ps1 first.' }
    $configuredApi='http://127.0.0.1:8000'
    $frontEnv=Join-Path $ProjectRoot '.env'
    if (Test-Path $frontEnv) {
        $line=Get-Content -LiteralPath $frontEnv | Where-Object { $_ -match '^\s*VITE_API_BASE_URL\s*=' } | Select-Object -First 1
        if ($line) { $configuredApi=($line -split '=',2)[1].Trim().Trim('"').Trim("'") }
    }
    $apiUri=$null
    if (-not [uri]::TryCreate($configuredApi,[System.UriKind]::Absolute,[ref]$apiUri) -or $apiUri.Host -notin @('127.0.0.1','localhost')) {
        throw 'VITE_API_BASE_URL must target a loopback host. The configured value is not printed.'
    }
    if ($Mode -eq 'Preview' -and -not (Test-Path (Join-Path $ProjectRoot 'dist\index.html'))) {
        throw 'Production build is missing. Run npm.cmd run build before using Preview mode.'
    }
    if ($Mode -eq 'Preview' -and ($BackendPort -ne 8000 -or $apiUri.Port -ne $BackendPort)) {
        throw 'Preview assets are built with the configured API URL; Preview mode requires the configured backend port 8000.'
    }

    $checkScript=Join-Path $PSScriptRoot 'check_environment.ps1'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $checkScript -BackendPort $BackendPort -FrontendPort $FrontendPort -SkipPortChecks
    if ($LASTEXITCODE -ne 0) { throw 'Environment verification failed. Resolve the reported missing requirements first.' }

    if (Test-Path $StatePath) {
        try { $State=Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json }
        catch { $State=[pscustomobject]@{ services=@() } }
    } else { $State=[pscustomobject]@{ services=@() } }
    if (-not $State.services) { $State.services=@() }

    # Reuse the local daemon only if its Ollama API identifies itself and responds.
    $ollamaReady=$false
    try { $null=Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2; $ollamaReady=$true } catch {}
    if (-not $ollamaReady -and -not $NoOllamaStart) {
        $ollama=Get-Command ollama.exe -ErrorAction SilentlyContinue
        if ($ollama) {
            Write-Host 'Ollama is not responding; starting a local ollama serve process.'
            $ollamaProcess=Start-OwnedProcess 'ollama:11434' 'ollama' $ollama.Source @('serve') $ProjectRoot 11434
            try { Wait-Ready { try{$null=Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2; $true}catch{$false} } 'Ollama' $ollamaProcess 25; $ollamaReady=$true }
            catch { Write-Warning 'Ollama did not start; the app will run, but local generation is unavailable.' }
        } else { Write-Warning 'Ollama is not installed; the app will run without local generation.' }
    }
    if ($ollamaReady) {
        try {
            $tags=Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3
            if (@($tags.models | Where-Object {$_.name -match '^qwen2\.5:3b(?:$|[-])'}).Count -eq 0) { Write-Warning 'Ollama is available but qwen2.5:3b is not installed. No model was downloaded.' }
            else { Write-Host 'Ollama and qwen2.5:3b are available locally.' }
        } catch { Write-Warning 'Ollama model list could not be read.' }
    }

    if (Get-HealthyBackend) { Write-Host "Reusing verified ContextIQ backend at $HealthUrl (not owned by this launcher)." }
    elseif (Test-PortOpen $BackendPort) { throw "Port $BackendPort is occupied by a service that did not identify as healthy ContextIQ; leaving it untouched." }
    else {
        Write-Host "Starting FastAPI on 127.0.0.1:$BackendPort ..."
        $priorCors=$env:CONTEXTIQ_CORS_ORIGINS
        $corsSource=$priorCors
        if (-not $corsSource) {
            $backendEnv=Join-Path $BackendRoot '.env'
            if (Test-Path $backendEnv) {
                $corsLine=Get-Content -LiteralPath $backendEnv | Where-Object {$_ -match '^\s*CONTEXTIQ_CORS_ORIGINS\s*='} | Select-Object -First 1
                if ($corsLine) { $corsSource=($corsLine -split '=',2)[1].Trim().Trim('"').Trim("'") }
            }
        }
        if (-not $corsSource) { $corsSource='http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173,http://localhost:4173' }
        $corsParts=@($corsSource -split ',' | ForEach-Object {$_.Trim()} | Where-Object {$_})
        foreach($origin in $corsParts) {
            $originUri=$null
            if (-not [uri]::TryCreate($origin,[System.UriKind]::Absolute,[ref]$originUri) -or $originUri.Host -notin @('127.0.0.1','localhost','::1')) {
                throw 'Refusing to start with non-loopback CORS origins. The configured values are not printed.'
            }
        }
        $expectedOrigin="http://127.0.0.1:$FrontendPort"
        if ($corsParts -notcontains $expectedOrigin) { $corsParts+= $expectedOrigin }
        $env:CONTEXTIQ_CORS_ORIGINS=$corsParts -join ','
        try { $backendProcess=Start-OwnedProcess "backend:$BackendPort" 'backend' $Python @('-m','uvicorn','app.main:app','--host','127.0.0.1','--port',"$BackendPort") $BackendRoot $BackendPort }
        finally { if ($null -eq $priorCors) { Remove-Item Env:CONTEXTIQ_CORS_ORIGINS -ErrorAction SilentlyContinue } else { $env:CONTEXTIQ_CORS_ORIGINS=$priorCors } }
        Wait-Ready { Get-HealthyBackend } 'FastAPI backend' $backendProcess 75
        # Windows venv python.exe is a launcher and can create the actual interpreter as a child.
        # Uvicorn logs that server PID. Record it too so shutdown can stop only this service's worker.
        $backendLog=Join-Path $LogRoot ("backend_{0}.err.log" -f $BackendPort)
        $workerMatch=Select-String -LiteralPath $backendLog -Pattern 'Started server process \[(\d+)\]' | Select-Object -Last 1
        if ($workerMatch -and $workerMatch.Matches[0].Groups[1].Value -ne "$($backendProcess.Id)") {
            $workerPid=[int]$workerMatch.Matches[0].Groups[1].Value
            try { $worker=Get-Process -Id $workerPid -ErrorAction Stop; Add-OwnedProcess "backend-worker:$BackendPort" $worker 'backend-worker' $BackendPort $worker.Path }
            catch { Write-Warning 'The Uvicorn worker PID could not be recorded. The backend launcher is recorded; check its log before using shutdown.' }
        }
        Write-Host 'Backend readiness verified; database health is connected.'
    }

    if (Get-HealthyFrontend) { Write-Host "Reusing verified ContextIQ frontend at $FrontendUrl (not owned by this launcher)." }
    elseif (Test-PortOpen $FrontendPort) { throw "Port $FrontendPort is occupied by a service that did not identify as ContextIQ; leaving it untouched." }
    else {
        if ($Mode -eq 'Development') {
            $args=@($Vite,'--configLoader','runner','--host','127.0.0.1','--port',"$FrontendPort",'--strictPort')
            $priorApi=$env:VITE_API_BASE_URL
            $env:VITE_API_BASE_URL="http://127.0.0.1:$BackendPort"
            try { $frontendProcess=Start-OwnedProcess "frontend:$FrontendPort" 'frontend' $Node $args $ProjectRoot $FrontendPort }
            finally { if ($null -eq $priorApi) { Remove-Item Env:VITE_API_BASE_URL -ErrorAction SilentlyContinue } else { $env:VITE_API_BASE_URL=$priorApi } }
        } else {
            $args=@($Vite,'preview','--configLoader','runner','--host','127.0.0.1','--port',"$FrontendPort",'--strictPort')
            $frontendProcess=Start-OwnedProcess "frontend:$FrontendPort" 'frontend' $Node $args $ProjectRoot $FrontendPort
        }
        Write-Host "Starting Vite $Mode on 127.0.0.1:$FrontendPort ..."
        Wait-Ready { Get-HealthyFrontend } 'Frontend' $frontendProcess 60
        Write-Host 'Frontend readiness verified.'
    }

    Write-Host "ContextIQ $Mode is ready: $FrontendUrl"
    Write-Host "Backend API: http://127.0.0.1:$BackendPort/ | health: $HealthUrl"
    if (-not $NoBrowser) { Start-Process $FrontendUrl | Out-Null; Write-Host 'Opened the local app in the default browser.' }
    if ($ollamaReady) { Write-Host 'Assistant availability is controlled by the local Ollama model status.' }
} finally {
    if ($lockStream) { $lockStream.Dispose() }
    Remove-Item -LiteralPath $LockPath -Force -ErrorAction SilentlyContinue
}

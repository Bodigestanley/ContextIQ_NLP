param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173,
    [switch]$SkipPortChecks
)

$ErrorActionPreference = 'Continue'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$BackendRoot = Join-Path $ProjectRoot 'backend'
$Results = [System.Collections.Generic.List[object]]::new()
$Failed = $false

function Add-Check([string]$Name, [ValidateSet('PASS','WARN','FAIL')][string]$Status, [string]$Detail) {
    $script:Results.Add([pscustomobject]@{ Check = $Name; Status = $Status; Detail = $Detail })
    if ($Status -eq 'FAIL') { $script:Failed = $true }
}

function Test-LoopbackPort([int]$Port) {
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $async = $client.BeginConnect([System.Net.IPAddress]::Loopback, $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne(250)) { return $false }
        $client.EndConnect($async)
        return $true
    } catch { return $false } finally { $client.Dispose() }
}

# Development machine baseline: Python 3.11; Node >=20.19 supports the locked Vite 6 toolchain.
$py = Get-Command python -ErrorAction SilentlyContinue
if ($py) {
    $versionText = & python --version 2>&1 | Out-String
    if ($versionText -match 'Python 3\.11\.') { Add-Check 'Python' 'PASS' ($versionText.Trim()) }
    else { Add-Check 'Python' 'FAIL' ("Expected Python 3.11; found " + $versionText.Trim()) }
} else { Add-Check 'Python' 'FAIL' 'Python was not found on PATH. Install Python 3.11.' }

$nodeText = (& node --version 2>$null | Out-String).Trim()
if ($nodeText -match '^v(\d+)\.(\d+)\.(\d+)') {
    $major = [int]$Matches[1]; $minor = [int]$Matches[2]
    if ($major -gt 20 -or ($major -eq 20 -and $minor -ge 19)) { Add-Check 'Node.js' 'PASS' $nodeText }
    else { Add-Check 'Node.js' 'FAIL' 'Install Node.js 20.19 or newer.' }
} else { Add-Check 'Node.js' 'FAIL' 'Node.js was not found. Install a supported Node.js release.' }

if (Get-Command npm.cmd -ErrorAction SilentlyContinue) {
    $npmText = (& npm.cmd --version 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -and $npmText) { Add-Check 'npm' 'PASS' ("npm " + $npmText) }
    else { Add-Check 'npm' 'FAIL' 'npm.cmd could not report its version.' }
} else { Add-Check 'npm' 'FAIL' 'npm.cmd was not found. Repair the Node.js installation.' }

$venvPython = Join-Path $BackendRoot '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $venvPython) {
    $venvVersion = (& $venvPython --version 2>&1 | Out-String).Trim()
    if ($venvVersion -match '^Python 3\.11\.') { Add-Check 'Backend virtual environment' 'PASS' 'Existing Python 3.11 environment found.' }
    else { Add-Check 'Backend virtual environment' 'FAIL' 'Existing .venv is not Python 3.11. Preserve it and review/rebuild manually.' }
    & $venvPython -c "import fastapi,uvicorn,sqlalchemy,pydantic,fitz,nltk,spacy,sklearn,sentence_transformers,torch,dotenv" *> $null
    if ($LASTEXITCODE -eq 0) { Add-Check 'Backend dependencies' 'PASS' 'Required backend imports succeeded.' }
    else { Add-Check 'Backend dependencies' 'FAIL' 'One or more backend imports failed. Run scripts/setup_contextiq.ps1 after reviewing the environment.' }
    & $venvPython -m pip check *> $null
    if ($LASTEXITCODE -eq 0) { Add-Check 'Python dependency consistency' 'PASS' 'pip check found no broken requirements.' }
    else { Add-Check 'Python dependency consistency' 'FAIL' 'pip check reported dependency conflicts; see pip output from setup.' }

    $nltkProbe = @'
import nltk, importlib.util
from pathlib import Path
from app.core.config import settings
nltk.data.path.insert(0, str(settings.nltk_data_dir))
try: nltk.data.find('tokenizers/punkt_tab')
except LookupError: raise SystemExit(2)
try: nltk.data.find('corpora/stopwords')
except LookupError: raise SystemExit(3)
if importlib.util.find_spec('en_core_web_sm') is None: raise SystemExit(4)
cache = settings.embedding_model_cache_dir / 'models--sentence-transformers--all-MiniLM-L6-v2' / 'snapshots'
revision = settings.embedding_model_revision
if not (cache / revision).is_dir(): raise SystemExit(5)
'@
    Push-Location $BackendRoot
    try { & $venvPython -c $nltkProbe *> $null; $resourceStatus=$LASTEXITCODE } finally { Pop-Location }
    switch ($resourceStatus) {
        0 { Add-Check 'NLP resources and MiniLM cache' 'PASS' 'punkt_tab, English stopwords, en_core_web_sm, and the pinned MiniLM snapshot are available.' }
        2 { Add-Check 'NLTK punkt_tab' 'WARN' 'Missing local resource. Install manually with: .\.venv\Scripts\python.exe -m nltk.downloader -d .\nltk_data punkt_tab' }
        3 { Add-Check 'NLTK stopwords' 'WARN' 'Missing local resource. Install manually with: .\.venv\Scripts\python.exe -m nltk.downloader -d .\nltk_data stopwords' }
        4 { Add-Check 'spaCy English model' 'WARN' 'en_core_web_sm is unavailable. Install manually with: .\.venv\Scripts\python.exe -m spacy download en_core_web_sm' }
        5 { Add-Check 'MiniLM embedding cache' 'WARN' 'Pinned model cache is missing. Indexing requires a deliberate model download; the checker will not download it.' }
        default { Add-Check 'NLP resources' 'WARN' 'Resource check could not complete; review the local Python environment.' }
    }
} else { Add-Check 'Backend virtual environment' 'FAIL' 'backend\.venv is missing. Run scripts/setup_contextiq.ps1.' }

if (Test-Path (Join-Path $ProjectRoot 'node_modules\vite\bin\vite.js')) {
    Add-Check 'Frontend dependencies' 'PASS' 'Vite and node_modules are present.'
} else { Add-Check 'Frontend dependencies' 'FAIL' 'Frontend dependencies are missing. Run scripts/setup_contextiq.ps1.' }

$ollamaExe = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollamaExe) { Add-Check 'Ollama installation' 'PASS' 'Ollama CLI is installed.' }
else { Add-Check 'Ollama installation' 'WARN' 'Ollama is optional. Install it separately if local LLM features are needed.' }
try {
    $tags = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3
    Add-Check 'Ollama service' 'PASS' 'Local Ollama API responds on loopback.'
    if (@($tags.models | Where-Object { $_.name -match '^qwen2\.5:3b(?:$|[-])' }).Count -gt 0) {
        Add-Check 'Qwen model' 'PASS' 'Configured qwen2.5:3b model is available locally.'
    } else { Add-Check 'Qwen model' 'WARN' 'qwen2.5:3b is not installed. Assistant generation will be unavailable; no download was attempted.' }
} catch { Add-Check 'Ollama service' 'WARN' 'Ollama API is not responding. Start the local service if Assistant generation is required.' }

# Inspect settings without printing their values or any document content.
if (Test-Path $venvPython) {
    $dbProbe = @'
from pathlib import Path
from sqlalchemy.engine import make_url
from app.core.config import settings
u=make_url(settings.database_url)
if u.get_backend_name() != 'sqlite': raise SystemExit(3)
p=Path(u.database)
if not p.is_absolute(): p=(Path.cwd()/p).resolve()
if not p.is_file(): raise SystemExit(2)
import sqlite3
c=sqlite3.connect('file:'+p.as_posix()+'?mode=ro',uri=True)
assert c.execute('select 1').fetchone()[0] == 1
c.close()
'@
    Push-Location $BackendRoot
    try { & $venvPython -c $dbProbe *> $null; $dbStatus=$LASTEXITCODE } finally { Pop-Location }
    if ($dbStatus -eq 0) { Add-Check 'SQLite database' 'PASS' 'Configured SQLite database exists and opens read-only.' }
    elseif ($dbStatus -eq 2) { Add-Check 'SQLite database' 'WARN' 'Configured database does not exist yet; app startup creates missing schema without deleting a database.' }
    else { Add-Check 'SQLite database' 'FAIL' 'Configured database is not an accessible local SQLite database.' }
    $corsProbe = @'
from app.core.config import settings
from urllib.parse import urlparse
origins=settings.cors_origins
if any(urlparse(o).hostname not in ('127.0.0.1','localhost','::1') for o in origins): raise SystemExit(2)
if urlparse(settings.ollama_base_url).hostname not in ('127.0.0.1','localhost','::1'): raise SystemExit(3)
'@
    Push-Location $BackendRoot
    try { & $venvPython -c $corsProbe *> $null; $corsStatus=$LASTEXITCODE } finally { Pop-Location }
    if ($corsStatus -eq 2) { Add-Check 'CORS origins' 'FAIL' 'Non-loopback CORS origins were found. Restrict backend origins to localhost/127.0.0.1 before launch.' }
    else { Add-Check 'CORS origins' 'PASS' 'Configured browser origins are loopback-only.' }
    if ($corsStatus -eq 3) { Add-Check 'Ollama URL safety' 'FAIL' 'Configured Ollama URL is not loopback-only. Its value is not printed.' }
    elseif ($corsStatus -eq 0) { Add-Check 'Ollama URL safety' 'PASS' 'Configured Ollama URL is loopback-only.' }
    else { Add-Check 'Ollama URL safety' 'WARN' 'Ollama URL safety could not be determined.' }
}

$storageDirs = @('backend/storage/uploads','backend/storage/extracted_text')
$storageOk = $true
foreach ($relative in $storageDirs) {
    $dir = Join-Path $ProjectRoot $relative
    if (-not (Test-Path -LiteralPath $dir -PathType Container)) { $storageOk = $false }
    else {
        $probe=Join-Path $dir ('.contextiq_access_check_' + [guid]::NewGuid().ToString('N'))
        try { $stream=[System.IO.File]::Open($probe,[System.IO.FileMode]::CreateNew,[System.IO.FileAccess]::Write,[System.IO.FileShare]::None); $stream.Dispose() }
        catch { $storageOk=$false }
        finally { Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue }
    }
}
if ($storageOk) { Add-Check 'PDF storage directories' 'PASS' 'Upload and extracted-text storage directories are writable.' }
else { Add-Check 'PDF storage directories' 'WARN' 'Storage directories are missing or not writable; app startup creates missing directories.' }

# Show variable presence/state only; never emit values.
$rootEnv = Join-Path $ProjectRoot '.env'
$backendEnv = Join-Path $BackendRoot '.env'
if ((Test-Path $rootEnv) -or (Test-Path $backendEnv)) { Add-Check 'Environment files' 'PASS' 'Local environment file(s) exist; values are not displayed.' }
else { Add-Check 'Environment files' 'WARN' 'No local .env files. Checked-in defaults will be used.' }

$drive = [System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($ProjectRoot))
if ($drive.IsReady) {
    $freeGB = [math]::Round($drive.AvailableFreeSpace / 1GB, 1)
    if ($drive.AvailableFreeSpace -lt 2GB) { Add-Check 'Disk space' 'WARN' ("Less than 2 GB free (reported $freeGB GB); large models and backups may need more space.") }
    else { Add-Check 'Disk space' 'PASS' ("$freeGB GB free.") }
} else { Add-Check 'Disk space' 'WARN' 'Free-space information is unavailable.' }

if (-not $SkipPortChecks) {
    foreach ($port in @($BackendPort,$FrontendPort)) {
        if (Test-LoopbackPort $port) { Add-Check "Port $port" 'WARN' 'Already has a loopback listener; startup will verify it is a ContextIQ service.' }
        else { Add-Check "Port $port" 'PASS' 'Available on loopback.' }
    }
}

$Results | Format-Table -AutoSize
if ($Failed) { exit 1 }
exit 0

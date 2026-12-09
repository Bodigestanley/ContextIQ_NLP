param([switch]$VerifyOnly)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$BackendRoot = Join-Path $ProjectRoot 'backend'
$VenvPython = Join-Path $BackendRoot '.venv\Scripts\python.exe'
$Requirements = Join-Path $BackendRoot 'requirements.txt'
$NodeModules = Join-Path $ProjectRoot 'node_modules'

function Invoke-Checked([string]$File, [string[]]$Arguments, [string]$WorkingDirectory) {
    Push-Location $WorkingDirectory
    try {
        & $File @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $File $($Arguments -join ' ')" }
    } finally { Pop-Location }
}

Write-Host 'ContextIQ setup: paths are resolved from this script; existing user data is not reset.'
if (-not (Test-Path $Requirements)) { throw 'backend/requirements.txt is missing.' }
if (-not (Test-Path (Join-Path $ProjectRoot 'package-lock.json'))) { throw 'package-lock.json is missing.' }

if (Test-Path $VenvPython) {
    $existingVersion = (& $VenvPython --version 2>&1 | Out-String).Trim()
    if ($existingVersion -notmatch '^Python 3\.11\.') {
        throw 'backend/.venv exists but is not Python 3.11. It was preserved; inspect it manually before replacing.'
    }
    Write-Host 'Reusing existing backend/.venv (Python 3.11).'
} else {
    if ($VerifyOnly) {
        Write-Host 'Backend virtual environment: missing (VerifyOnly mode made no changes).'
        if (Test-Path (Join-Path $NodeModules 'vite\bin\vite.js')) { Write-Host 'Frontend dependencies: present.' }
        else { Write-Host 'Frontend dependencies: missing.' }
        exit 1
    }
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) { Invoke-Checked 'py' @('-3.11','-m','venv',$VenvPython.Replace('\Scripts\python.exe','')) $ProjectRoot }
    else {
        $python = Get-Command python -ErrorAction SilentlyContinue
        if (-not $python -or ((& python --version 2>&1 | Out-String) -notmatch 'Python 3\.11\.')) {
            throw 'Python 3.11 is required. Install it, then rerun this script.'
        }
        Invoke-Checked 'python' @('-m','venv',(Join-Path $BackendRoot '.venv')) $ProjectRoot
    }
}

if ($VerifyOnly) {
    $imports = @'
import fastapi,uvicorn,sqlalchemy,pydantic,fitz,nltk,spacy,sklearn,sentence_transformers,torch,dotenv
'@
    & $VenvPython -c $imports *> $null
    if ($LASTEXITCODE -eq 0) { Write-Host 'Backend dependencies: present.' }
    else { Write-Host 'Backend dependencies: installation needed (not installed in VerifyOnly mode).' }
    if (Test-Path (Join-Path $NodeModules 'vite\bin\vite.js')) { Write-Host 'Frontend dependencies: present.' }
    else { Write-Host 'Frontend dependencies: installation needed (not installed in VerifyOnly mode).' }
    Write-Host 'VerifyOnly: no files, packages, environment configuration, or model assets were changed.'
    exit 0
}

$imports = 'import fastapi,uvicorn,sqlalchemy,pydantic,fitz,nltk,spacy,sklearn,sentence_transformers,torch,dotenv'
& $VenvPython -c $imports *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing backend dependencies from backend/requirements.txt...'
    Invoke-Checked $VenvPython @('-m','pip','install','-r',$Requirements) $BackendRoot
} else { Write-Host 'Backend imports already work; skipping dependency reinstall.' }

& $VenvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'pip check found conflicts after setup.' }

if (-not (Test-Path $NodeModules)) {
    Write-Host 'Installing frontend dependencies from package-lock.json with npm ci...'
    Invoke-Checked 'npm.cmd' @('ci','--no-audit','--no-fund') $ProjectRoot
} else { Write-Host 'node_modules exists; skipping npm ci to avoid needless reinstall.' }

# Create only local working directories; never truncate or replace an existing database.
@('storage','storage\uploads','storage\extracted_text','nltk_data','model_cache') | ForEach-Object {
    $path = Join-Path $BackendRoot $_
    if (-not (Test-Path $path)) { New-Item -ItemType Directory -Path $path | Out-Null }
}

# Seed examples only when target config is absent. Existing user configuration is never overwritten.
$configPairs = @(
    @{ Example = (Join-Path $ProjectRoot '.env.example'); Target = (Join-Path $ProjectRoot '.env') },
    @{ Example = (Join-Path $BackendRoot '.env.example'); Target = (Join-Path $BackendRoot '.env') }
)
foreach ($pair in $configPairs) {
    if ((Test-Path $pair.Example) -and -not (Test-Path $pair.Target)) {
        Copy-Item -LiteralPath $pair.Example -Destination $pair.Target
        Write-Host ("Created missing example configuration: " + [System.IO.Path]::GetFileName($pair.Target))
    }
}

Write-Host 'Checking local NLP/model assets; no model downloads are performed.'
Push-Location $BackendRoot
try {
    & $VenvPython -c "import nltk; from app.core.config import settings; nltk.data.path.insert(0,str(settings.nltk_data_dir)); nltk.data.find('tokenizers/punkt_tab'); nltk.data.find('corpora/stopwords')" *> $null
    $nltkStatus=$LASTEXITCODE
    & $VenvPython -c "import en_core_web_sm" *> $null
    $spacyStatus=$LASTEXITCODE
    $revision = (& $VenvPython -c "from app.core.config import settings; print(settings.embedding_model_revision)" 2>$null | Out-String).Trim()
    $cacheRoot = (& $VenvPython -c "from app.core.config import settings; print(settings.embedding_model_cache_dir)" 2>$null | Out-String).Trim()
} finally { Pop-Location }
if ($nltkStatus -ne 0) { Write-Warning 'NLTK data is incomplete. Install manually with: .\.venv\Scripts\python.exe -m nltk.downloader -d .\nltk_data punkt_tab stopwords' }
if ($spacyStatus -ne 0) { Write-Warning 'spaCy model is missing. Install manually with: .\.venv\Scripts\python.exe -m spacy download en_core_web_sm' }
if ($revision -and -not (Test-Path (Join-Path $cacheRoot "models--sentence-transformers--all-MiniLM-L6-v2\snapshots\$revision"))) {
    Write-Warning 'Pinned MiniLM model snapshot is missing. Download it deliberately when indexing is needed; setup will not download model weights.'
}

Write-Host 'Setup checks complete. Existing PDFs and SQLite data were not modified.'

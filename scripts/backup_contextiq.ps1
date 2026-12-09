param([string]$DestinationDirectory = (Join-Path $env:LOCALAPPDATA 'ContextIQ\backups'))

$ErrorActionPreference = 'Stop'
$ProjectRoot=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$BackendRoot=Join-Path $ProjectRoot 'backend'
$Python=Join-Path $BackendRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { throw 'Backend Python environment not found. Run scripts/setup_contextiq.ps1 first.' }
if (-not [System.IO.Path]::IsPathRooted($DestinationDirectory)) { $DestinationDirectory=Join-Path $ProjectRoot $DestinationDirectory }
$DestinationDirectory=[System.IO.Path]::GetFullPath($DestinationDirectory)
New-Item -ItemType Directory -Path $DestinationDirectory -Force | Out-Null

$backupCode=@'
import hashlib, os, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy.engine import make_url
from app.core.config import settings
url=make_url(settings.database_url)
if url.get_backend_name() != 'sqlite':
    raise SystemExit('Backup utility supports the configured SQLite database only.')
source=Path(url.database)
if not source.is_absolute(): source=(Path.cwd()/source).resolve()
if not source.is_file(): raise SystemExit('Configured SQLite database does not exist; no backup created.')
target_dir=Path(sys.argv[1]).resolve()
target_dir.mkdir(parents=True,exist_ok=True)
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
target=target_dir/f'contextiq_{stamp}.sqlite3'
if target.exists(): raise SystemExit('Timestamped backup target already exists; no file overwritten.')
src=sqlite3.connect(f'file:{source.as_posix()}?mode=ro',uri=True,timeout=20)
dst=sqlite3.connect(str(target),timeout=20)
try:
    src.backup(dst,pages=256,sleep=0.05)
    dst.commit()
    result=dst.execute('PRAGMA integrity_check').fetchone()[0]
    if result != 'ok': raise RuntimeError('Backup integrity verification failed.')
    source_tables={r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    backup_tables={r[0] for r in dst.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if source_tables != backup_tables: raise RuntimeError('Backup table set differs from source.')
finally:
    dst.close(); src.close()
digest=hashlib.sha256(target.read_bytes()).hexdigest()
print(f'BACKUP_OK={target}')
print(f'CREATED_UTC={stamp}')
print(f'SIZE_BYTES={target.stat().st_size}')
print(f'SHA256={digest}')
print('INTEGRITY=ok')
'@
Push-Location $BackendRoot
try {
    $backupCode | & $Python - $DestinationDirectory
    if ($LASTEXITCODE -ne 0) { throw 'SQLite online backup failed; see the safe diagnostic above.' }
} finally { Pop-Location }
Write-Host 'Back up the associated backend/storage/uploads and backend/storage/extracted_text directories through your approved private backup process; the database alone cannot restore PDF files.'

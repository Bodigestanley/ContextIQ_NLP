param([string]$OutputDirectory = (Join-Path (Split-Path $PSScriptRoot -Parent) 'submission'))

$ErrorActionPreference = 'Stop'
$ProjectRoot=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$ProjectRootUri=[Uri]($ProjectRoot.TrimEnd('\') + '\')
if (-not [System.IO.Path]::IsPathRooted($OutputDirectory)) { $OutputDirectory=Join-Path $ProjectRoot $OutputDirectory }
$OutputDirectory=[System.IO.Path]::GetFullPath($OutputDirectory)
if (-not $OutputDirectory.StartsWith($ProjectRoot,[System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'For this script, choose an output directory within the project. The archive uses an explicit allowlist and excludes its output directory.'
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$zipPath=Join-Path $OutputDirectory "ContextIQ_Source_Submission_$stamp.zip"
$files=[System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)

function Add-Tree([string]$RelativeRoot) {
    $root=Join-Path $ProjectRoot $RelativeRoot
    if (-not (Test-Path -LiteralPath $root -PathType Container)) { return }
    Get-ChildItem -LiteralPath $root -File -Recurse -Force | ForEach-Object {
        $relative=[Uri]::UnescapeDataString($ProjectRootUri.MakeRelativeUri([Uri]$_.FullName).ToString()).Replace('/','\')
        $lower=$relative.ToLowerInvariant()
        if ($lower.StartsWith('submission\') -or $lower.StartsWith('backend\storage\') -or $lower.StartsWith('backend\model_cache\') -or $lower.StartsWith('backend\nltk_data\')) { return }
        if ($lower -match '(^|\\)(node_modules|\.venv|__pycache__|\.pytest_cache|\.npm-cache)(\\|$)') { return }
        if ($lower -match '\.(pdf|db|sqlite|sqlite3|zip|log|pyc|pyo|whl)$' -or [System.IO.Path]::GetFileName($lower) -eq '.env') { return }
        if ($lower -match '(^|\\)(uploads|extracted_text|model_cache|nltk_data|storage|backups)(\\|$)') { return }
        [void]$files.Add($relative)
    }
}

@('src','docs','backend\app','backend\tests','backend\scripts','scripts','tests') | ForEach-Object { Add-Tree $_ }
@(
 'index.html','vite.config.js','package.json','package-lock.json','.env.example','.gitignore',
 'backend\requirements.txt','backend\.env.example',
 'README.md','START_CONTEXTIQ.bat','STOP_CONTEXTIQ.bat'
) | ForEach-Object { if (Test-Path (Join-Path $ProjectRoot $_) -PathType Leaf) { [void]$files.Add($_) } }

# Include only explicitly sanitized aggregates and charts. Item-level prompts, answers, chunk
# references, retrieval traces, per-request JSON, and corpus-derived topic-term labels are excluded.
@(
 'evaluation\STAGE8_EVALUATION_REPORT.md','evaluation\STAGE8_1_IMPROVEMENT_REPORT.md',
 'evaluation\metrics.csv','evaluation\sanitized_aggregate_metrics.json',
 'evaluation\sanitized_stage11_7_metrics.json',
 'evaluation\sanitized_stage11_8_metrics.json',
 'evaluation\retrieval_quality.svg','evaluation\rag_duration.svg',
 'evaluation\stage8_1\retrieval_comparison.csv',
 'evaluation\stage8_1\stage8_1_metrics.svg',
 'evaluation\run_retrieval.py','evaluation\evaluate_nlp.py','evaluation\evaluate_saved_runs.py',
 'evaluation\run_rag_evaluation.py','evaluation\build_artifacts.py',
 'evaluation\stage8_1\run_retrieval_comparison.py','evaluation\stage8_1\build_chart.py',
 'evaluation\sanitize_submission_metrics.py'
) | ForEach-Object { if (Test-Path (Join-Path $ProjectRoot $_) -PathType Leaf) { [void]$files.Add($_) } }

if (-not $files.Contains('docs\SUBMISSION_PACKAGE_GUIDE.md') -or -not $files.Contains('docs\SUBMISSION_PACKAGE_CONTENTS.md')) {
    throw 'The source package guide and contents/privacy note must be prepared under docs/.'
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -AssemblyName System.IO.Compression
$archive=[System.IO.Compression.ZipFile]::Open($zipPath,[System.IO.Compression.ZipArchiveMode]::Create)
try {
    foreach($relative in ($files | Sort-Object)) {
        $source=Join-Path $ProjectRoot $relative
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { continue }
        $entryName=$relative.Replace('\','/')
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,$source,$entryName,[System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
    }
} finally { $archive.Dispose() }

# Inspect the resulting central directory using the same explicit privacy rules.
$zip=[System.IO.Compression.ZipFile]::OpenRead($zipPath)
try {
    $unsafe=$zip.Entries | Where-Object {
        $_.FullName -match '(^|/)(node_modules|\.venv|storage|uploads|extracted_text|model_cache|nltk_data|submission)(/|$)' -or
        $_.FullName -match '\.(pdf|db|sqlite|sqlite3|log|pyc|pyo)$' -or
        [System.IO.Path]::GetFileName($_.FullName) -eq '.env'
    }
    if ($unsafe) { throw ('Archive inspection found excluded/private paths: ' + (($unsafe | ForEach-Object FullName) -join ', ')) }
    Write-Host ("Archive: $zipPath")
    Write-Host ("Files: {0}; bytes: {1}" -f $zip.Entries.Count,(Get-Item $zipPath).Length)
    Write-Host 'Archive inspection: no database, PDFs, environment secrets, model caches, virtualenv, dependencies, or logs found.'
} finally { $zip.Dispose() }

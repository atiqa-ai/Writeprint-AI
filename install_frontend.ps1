param(
    [Parameter(Mandatory=$false)]
    [string]$ProjectPath = (Get-Location).Path
)
$ErrorActionPreference = 'Stop'
$sourceDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$project = (Resolve-Path -LiteralPath $ProjectPath).Path
if (-not (Test-Path (Join-Path $project 'train_models.py'))) {
    throw "Wrong target directory. train_models.py not found in $project"
}
foreach ($name in @('ai_detector.joblib', 'author_identifier.joblib')) {
    if (-not (Test-Path (Join-Path $project "models\$name"))) {
        throw "Saved model not found: models\$name. No files changed."
    }
}
foreach ($name in @('app.py','writeprint_analysis.py','frontend_requirements.txt')) {
    if (-not (Test-Path (Join-Path $sourceDir $name))) {
        throw "Upgrade file missing: $name. No files changed."
    }
}
$backup = Join-Path $project ("app.backup_" + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.py')
if (Test-Path (Join-Path $project 'app.py')) {
    Copy-Item (Join-Path $project 'app.py') $backup -ErrorAction Stop
    Write-Host "[BACKUP] Previous app.py saved to $backup"
}
Copy-Item (Join-Path $sourceDir 'app.py') (Join-Path $project 'app.py') -Force
Copy-Item (Join-Path $sourceDir 'writeprint_analysis.py') (Join-Path $project 'writeprint_analysis.py') -Force
Copy-Item (Join-Path $sourceDir 'frontend_requirements.txt') (Join-Path $project 'frontend_requirements.txt') -Force
New-Item -ItemType Directory -Path (Join-Path $project '.streamlit') -Force | Out-Null
$configTarget = Join-Path $project '.streamlit\config.toml'
if (Test-Path $configTarget) {
    Copy-Item $configTarget ($configTarget + '.backup_' + (Get-Date -Format 'yyyyMMdd_HHmmss')) -Force
}
Copy-Item (Join-Path $sourceDir '.streamlit\config.toml') $configTarget -Force
Write-Host '[SUCCESS] Frontend upgraded. Existing models, data, and training scripts were not modified.'
Write-Host '[NEXT] python -m pip install -r frontend_requirements.txt'
Write-Host '[NEXT] python -m streamlit run app.py'

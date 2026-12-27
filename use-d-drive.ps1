# Sources D:\Atmos twin AI\.cache for all package managers, temp files, and ML caches
# Run in PowerShell before installing/running:  . .\use-d-drive.ps1

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$CacheRoot = Join-Path $ProjectRoot ".cache"

$Dirs = @("pip", "tmp", "npm", "torch", "hf")
foreach ($d in $Dirs) {
    New-Item -ItemType Directory -Force -Path (Join-Path $CacheRoot $d) | Out-Null
}

$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:TEMP = Join-Path $CacheRoot "tmp"
$env:TMP = Join-Path $CacheRoot "tmp"
$env:npm_config_cache = Join-Path $CacheRoot "npm"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:HF_HOME = Join-Path $CacheRoot "hf"

Write-Host "All pip, npm, temp, and ML caches redirected to $CacheRoot" -ForegroundColor Green

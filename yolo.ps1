# 用法：.\yolo.ps1 check
#       .\yolo.ps1 predict --source .\outputs\a.jpg
# 说明：直接用工程自带的 .venv 跑，不污染系统 Python。

param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Args
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONPATH = Join-Path $root 'src'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host "找不到 .venv，先跑一次 .\setup.ps1" -ForegroundColor Yellow
    exit 1
}

Set-Location -LiteralPath $root
& $py -m myyolo @Args
exit $LASTEXITCODE

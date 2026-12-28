# 用法：.\yolo.ps1 check
#       .\yolo.ps1 predict --source .\outputs\a.jpg
# 说明：环境不在工程里，统一用 D:\pyenvs\yanyun-ml（与燕云卡刀共用一份）；
#       环境缺失时跑一次 .\setup.ps1 重建。

param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Args
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONPATH = Join-Path $root 'src'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$py = 'D:\pyenvs\yanyun-ml\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host "找不到共享环境 D:\pyenvs\yanyun-ml，先跑一次 .\setup.ps1" -ForegroundColor Yellow
    exit 1
}

Set-Location -LiteralPath $root
& $py -m myyolo @Args
exit $LASTEXITCODE

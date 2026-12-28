# 在别的机器上重建环境时用这个；本机已经把 .venv 整包搬过来了，不用重跑。
# 用法：右键“使用 PowerShell 运行”，或在当前目录执行 .\setup.ps1

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

Write-Host '==> 创建 .venv' -ForegroundColor Cyan
if (Test-Path -LiteralPath '.\.venv') {
    Write-Host '    已存在 .venv，跳过创建' -ForegroundColor DarkGray
} else {
    python -m venv .venv
}

$py = Join-Path $root '.venv\Scripts\python.exe'

Write-Host '==> 升级 pip' -ForegroundColor Cyan
& $py -m pip install -U pip

Write-Host '==> 安装 CUDA 版 torch（约 2.5 GB，慢）' -ForegroundColor Cyan
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

Write-Host '==> 安装 ultralytics / opencv' -ForegroundColor Cyan
& $py -m pip install ultralytics opencv-python

Write-Host '==> 检查环境' -ForegroundColor Cyan
$env:PYTHONPATH = Join-Path $root 'src'
& $py -m myyolo check

# 环境不在工程里：统一放在 D:\pyenvs\yanyun-ml，与燕云卡刀共用同一份。
# 只有在那份环境缺失（换机器 / 误删）时才需要跑这个脚本重建。
# 用法：右键“使用 PowerShell 运行”，或在当前目录执行 .\setup.ps1

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

$envRoot = 'D:\pyenvs\yanyun-ml'
$py = Join-Path $envRoot 'Scripts\python.exe'

if (Test-Path -LiteralPath $py) {
    Write-Host "==> 共享环境已存在：$envRoot" -ForegroundColor DarkGray
} else {
    Write-Host "==> 创建共享环境 $envRoot" -ForegroundColor Cyan
    if (-not (Test-Path -LiteralPath 'D:\pyenvs')) {
        New-Item -ItemType Directory -Path 'D:\pyenvs' | Out-Null
    }
    python -m venv $envRoot
    & $py -m pip install -U pip
    Write-Host '==> 安装 CUDA 版 torch（约 2.5 GB，慢）' -ForegroundColor Cyan
    & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    Write-Host '==> 安装 ultralytics / opencv / 采集库' -ForegroundColor Cyan
    & $py -m pip install ultralytics opencv-python mss dxcam bettercam numpy
}

Write-Host '==> 检查环境' -ForegroundColor Cyan
$env:PYTHONPATH = Join-Path $root 'src'
& $py -m myyolo check

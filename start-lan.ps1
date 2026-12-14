# 从项目目录启动专用虚拟环境，确保配置路径、工作区和会话数据不受终端当前位置影响。
param(
    [string]$ListenAddress = '0.0.0.0',
    [ValidateRange(1, 65535)][int]$ListenPort = 8787
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtimePython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtimePython)) {
    throw 'Create the environment first: python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -e ".[hands]"'
}

# 保持服务在当前终端运行，Ctrl+C 停止；不创建后台进程或修改系统防火墙。
& $runtimePython -m nanomuse serve --config 'config/config.toml' --host $ListenAddress --port $ListenPort
exit $LASTEXITCODE

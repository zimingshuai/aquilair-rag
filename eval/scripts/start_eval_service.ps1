<#
.SYNOPSIS
    启动「评估实例」：独立端口 + 独立日志目录的 rag-servers 检索服务。

.DESCRIPTION
    评估实例与 8001 生产服务共用同一个 Milvus 与向量服务，但：
      - 端口默认 9609，不与生产 8001 冲突；
      - 通过环境变量 RAG_LOG_DIR 把日志与检索 trace JSONL 隔离到
        eval\reports\logs（必须在进程启动前设置，本脚本负责设置）；
      - 只做检索与条目读取，不调用 /api/ontology/sync 就不会写库。
    启动后保持本窗口运行；评估命令见 eval\README.md（默认即指向本实例）。

.PARAMETER Port
    监听端口，默认 9609。

.PARAMETER BindHost
    监听地址，默认 127.0.0.1（仅本机访问）。

.PARAMETER LogDir
    日志根目录（绝对路径）；缺省为 eval\reports\logs。
#>
[CmdletBinding()]
param(
    [int]$Port = 9609,
    [string]$BindHost = "127.0.0.1",
    [string]$LogDir = ""
)

$ErrorActionPreference = "Stop"

# 目录定位：脚本在 eval\scripts 下，向上两级得到仓库根与 eval 目录。
$evalDir = Split-Path -Parent $PSScriptRoot
$repoRoot = Split-Path -Parent $evalDir
$ragDir = Join-Path $repoRoot "rag-servers"
$python = Join-Path $ragDir ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    Write-Error "未找到项目解释器：$python（先在 rag-servers 目录执行 uv sync）"
    exit 1
}
if ([string]::IsNullOrWhiteSpace($LogDir)) {
    $LogDir = Join-Path $evalDir "reports\logs"
}

# RAG_LOG_DIR：非空时覆盖 config.ini [logger] log_dir，检索 trace JSONL 一并迁移。
$env:RAG_LOG_DIR = $LogDir

Write-Host "评估实例启动中：端口 $Port（$BindHost），日志目录 $LogDir"
Write-Host "停止：Ctrl+C"
Write-Host "评估：python eval\scripts\run_eval.py   （默认即指向本实例）"

Push-Location $ragDir
try {
    & $python -m uvicorn api.admin:admin_app --host $BindHost --port $Port
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode

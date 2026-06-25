$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

python -m uvicorn --app-dir src digital_human_demo.demo_server:app --host 127.0.0.1 --port 8780

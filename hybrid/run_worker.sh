#!/usr/bin/env bash
# Sobe o worker GPU em casa (background). Log: voz_deadpool/hybrid/worker.log
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

if ! grep -q '^WORKER_KEY=' voz_deadpool/discord_bot/.env; then
  echo "WORKER_KEY ausente no discord_bot/.env" >&2
  exit 1
fi

# ps -W do Git Bash não mostra a linha de comando; usa WMI via PowerShell pra achar só o worker
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*hybrid/worker.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" >/dev/null 2>&1 || true
sleep 1

(nohup voz_deadpool/.venv/Scripts/python.exe -u voz_deadpool/hybrid/worker.py > voz_deadpool/hybrid/worker.log 2>&1 & disown)
sleep 2
echo "worker subindo — acompanhe: tail -f voz_deadpool/hybrid/worker.log"

#!/usr/bin/env bash
# Sobe o worker GPU em casa (background). Log: hybrid/worker.log
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! grep -q '^WORKER_KEY=' "$ROOT/discord_bot/.env" 2>/dev/null; then
  echo "WORKER_KEY ausente no discord_bot/.env" >&2
  exit 1
fi

if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
  PY="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi

# ps -W do Git Bash não mostra a linha de comando; usa WMI via PowerShell pra achar só o worker
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*hybrid/worker.py*' -or \$_.CommandLine -like '*hybrid\\worker.py*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" >/dev/null 2>&1 || true
sleep 1

(nohup "$PY" -u "$ROOT/hybrid/worker.py" > "$ROOT/hybrid/worker.log" 2>&1 & disown)
sleep 2
echo "worker subindo — acompanhe: tail -f hybrid/worker.log"

#!/usr/bin/env bash
# Sobe o worker GPU em casa (background). Log: voz_deadpool/hybrid/worker.log
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

if ! grep -q '^WORKER_KEY=' voz_deadpool/discord_bot/.env; then
  echo "WORKER_KEY ausente no discord_bot/.env" >&2
  exit 1
fi

pids=$(ps -W 2>/dev/null | grep -i 'hybrid/worker.py' | awk '{print $4}')
for p in $pids; do taskkill //F //T //PID "$p" >/dev/null 2>&1 || true; done

(nohup voz_deadpool/.venv/Scripts/python.exe -u voz_deadpool/hybrid/worker.py > voz_deadpool/hybrid/worker.log 2>&1 & disown)
sleep 2
echo "worker subindo — acompanhe: tail -f voz_deadpool/hybrid/worker.log"

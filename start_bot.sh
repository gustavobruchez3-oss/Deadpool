#!/usr/bin/env bash
# Sobe o bot do Deadpool em modo local (o cérebro é a API OpenAI-compatible do .env).
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
  PY="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi

echo "subindo bot..."
exec "$PY" -u "$ROOT/discord_bot/bot.py"

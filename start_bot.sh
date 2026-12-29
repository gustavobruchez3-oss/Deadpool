#!/usr/bin/env bash
# Sobe o Ollama (se não estiver rodando) e o bot do Deadpool.
set -e
cd "$(dirname "$0")/.."

if ! curl -s -m 2 http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "iniciando ollama..."
  nohup /c/Users/SnyX/ollama_portable/ollama.exe serve >/tmp/ollama_serve.log 2>&1 &
  sleep 3
fi

echo "subindo bot..."
exec voz_deadpool/.venv/Scripts/python.exe voz_deadpool/discord_bot/bot.py

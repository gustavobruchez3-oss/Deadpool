# Modo híbrido — bot no VPS + GPU em casa

```
Discord ◄──► VPS (bot.py, leve: só Discord + recepção de voz)
                 │
                 └── Tailscale (rede privada, criptografada)
                          │
                     PC em casa (worker.py: Whisper + XTTS na GPU)
                          │
                          └── API OpenAI-compatible (DeepSeek, OpenRouter, OpenAI...)
```

O VPS só precisa de ~512MB–1GB de RAM e **não tem GPU**. Tudo que é pesado
fica no worker rodando na GPU de casa, exposto só na rede do Tailscale.
O cérebro (LLM) roda no worker via API OpenAI-compatible — o VPS não precisa
de chave de LLM.

## 1. PC em casa (worker GPU)

1. Instale o Tailscale: https://tailscale.com/download/windows → login.
2. Veja o IP do PC: `tailscale ip -4` (ex.: `100.x.x.x`).
3. No `discord_bot/.env` preencha:
   - `WORKER_KEY=...` (é a senha do worker — use a mesma no VPS)
   - `OPENAI_API_KEY=...` e, se quiser, `OPENAI_BASE_URL` / `OPENAI_MODEL`
4. (Recomendado) pra escutar só no Tailscale, adicione no `.env`:
   ```
   WORKER_HOST=100.x.x.x
   WORKER_PORT=8787
   ```
5. Rode o worker:
   ```bash
   ./hybrid/run_worker.sh
   tail -f hybrid/worker.log   # deve mostrar "[worker] ouvindo..."
   ```
   O worker aquece Whisper e XTTS na subida (~20s).

## 2. VPS (bot leve)

Requisitos: Ubuntu 22.04/24.04, 1 vCPU, 1GB RAM (2GB folgado), Docker.

1. Instale Docker e Tailscale:
   ```bash
   curl -fsSL https://get.docker.com | sh
   curl -fsSL https://tailscale.com/install.sh | sh
   tailscale up
   ```
2. Copie a pasta do projeto pro VPS (ex.: `/opt/Deadpool`) — não precisa do
   `.venv`, `dataset`, `separated`, `raw`, `refs`.
3. Crie `discord_bot/.env.vps`:
   ```bash
   cp hybrid/.env.vps.example discord_bot/.env.vps
   nano discord_bot/.env.vps
   ```
   Preencha `DISCORD_TOKEN`, `REMOTE_WORKER_URL=http://IP_TAILSCALE_DO_PC:8787`
   e `WORKER_KEY` (a mesma do PC). Não coloque `OPENAI_API_KEY` aqui.
4. Teste a rede:
   ```bash
   curl -s -H "X-Worker-Key: SUA_CHAVE" http://IP_TAILSCALE_DO_PC:8787/health
   # {"ok": true, "warm": true}  ("warm": false enquanto Whisper/XTTS ainda carregam)
   ```
5. Suba o bot:
   ```bash
   cd hybrid
   docker compose up -d --build
   docker logs -f deadpool-bot
   ```
   Deve aparecer `logado como Deadpool#...`, `[boot] worker remoto ok` e
   `[vc] conectei no boot em ...`.

## 3. Desligar o bot local

Não rode o `bot.py` local e o do VPS ao mesmo tempo (mesmo token, os dois
disputam a call). Desligue o local antes de subir o do VPS.

## Como funciona por dentro

| Endpoint worker | Usado pra |
|---|---|
| `GET /health` | checagem no boot / teste de rede |
| `POST /stt` (PCM 48k stereo) | Whisper transcreve a fala da call |
| `POST /brain` (system/history/user) | API OpenAI-compatible gera a resposta |
| `POST /tts` (texto → wav) | `/voz`, `/falar`, fallback |
| `POST /tts_stream` (parts → PCM 48k) | voz na call em streaming (1º chunk ~0,7s) |

- Tudo autenticado por `X-Worker-Key` (401 sem chave), comparado em tempo constante.
- Limites de payload: STT 24 MB, TTS 2000 caracteres, stream até 6 partes.
- No VPS o `torch`, o `coqui-tts` e o `faster-whisper` **não** são instalados:
  a imagem é pequena (~300MB) e sobe rápido.
- Se o worker cair, a fala cai no fallback `edge-tts` do próprio VPS (voz
  padrão do Antonio) — o bot não fica mudo.
- O `.env` do PC é carregado pelo worker (`override=False`): variáveis do
  sistema têm prioridade.

## Custo estimado

VPS 1GB: ~R$20–30/mês. Worker: sua luz de casa. API do LLM: depende do provider
(DeepSeek costuma sair bem barato no volume de uma call).

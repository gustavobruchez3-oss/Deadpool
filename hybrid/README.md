# Modo híbrido — bot no VPS + GPU em casa

> **Deploy atual (29/12/2026):** bot rodando no VPS Hostinger (`ssh root@189.73.135.93`,
> Tailscale `100.118.56.75`, container `deadpool-bot`, `/opt/voz_deadpool`), worker na GPU
> em casa (`100.110.198.86:8787`, firewall liberado só pra faixa Tailscale `100.64.0.0/10`).
> Comandos: `docker logs -f deadpool-bot` no VPS; `./voz_deadpool/hybrid/run_worker.sh` no PC
> (o worker precisa estar rodando pra voz/brain funcionarem).

```
Discord ──► VPS (bot.py, leve: só Discord + recepção de voz)
                 │  Tailscale (rede privada, criptografada)
                 ▼
            PC em casa (worker.py: Whisper + Ollama + XTTS na GPU)
```

O VPS só precisa de ~512MB–1GB de RAM e **não tem GPU**. Tudo que é pesado
fica no worker rodando na 4060 Ti de casa, exposto só na rede do Tailscale.

## 1. PC em casa (worker GPU)

1. Instale o Tailscale: https://tailscale.com/download/windows → login.
2. Veja o IP do PC: `tailscale ip -4` (ex.: `100.101.102.103`).
3. No `voz_deadpool/discord_bot/.env` já existe um `WORKER_KEY=...`
   (é a senha do worker — guarde pra usar no VPS).
4. (Recomendado) pra escutar só no Tailscale, adicione no `.env`:
   ```
   WORKER_HOST=100.101.102.103
   WORKER_PORT=8787
   ```
5. Rode o worker:
   ```bash
   ./voz_deadpool/hybrid/run_worker.sh
   tail -f voz_deadpool/hybrid/worker.log   # deve mostrar "[worker] ouvindo..."
   ```
   O worker aquece Whisper e XTTS na subida (~20s) e mantém o Ollama local.

## 2. VPS (bot leve)

Requisitos: Ubuntu 22.04/24.04, 1 vCPU, 1GB RAM (2GB folgado), Docker.

1. Instale Docker e Tailscale:
   ```bash
   curl -fsSL https://get.docker.com | sh
   curl -fsSL https://tailscale.com/install.sh | sh
   tailscale up
   ```
2. Copie a pasta `voz_deadpool/` pro VPS (ex.: `/opt/voz_deadpool`) —
   não precisa do `.venv`, `dataset`, `separated`, `raw`, `refs`.
3. Crie `voz_deadpool/discord_bot/.env.vps`:
   ```bash
   cp voz_deadpool/hybrid/.env.vps.example voz_deadpool/discord_bot/.env.vps
   nano voz_deadpool/discord_bot/.env.vps
   ```
   Preencha `DISCORD_TOKEN`, `REMOTE_WORKER_URL=http://IP_TAILSCALE_DO_PC:8787`
   e `WORKER_KEY` (a mesma do PC).
4. Teste a rede:
   ```bash
   curl -s -H "X-Worker-Key: SUA_CHAVE" http://IP_TAILSCALE_DO_PC:8787/health
   # {"ok": true}
   ```
5. Suba o bot:
   ```bash
   cd voz_deadpool/hybrid
   docker compose up -d --build
   docker logs -f deadpool-bot
   ```
   Deve aparecer `logado como Deadpool#3482`, `[boot] worker remoto ok` e
   `[vc] conectei no boot em ・no game`.

## 3. Desligar o bot local

Não rode o `bot.py` local e o do VPS ao mesmo tempo (mesmo token, os dois
disputam a call). Desligue o local antes de subir o do VPS.

## Como funciona por dentro

| Endpoint worker | Usado pra |
|---|---|
| `GET /health` | checagem no boot / teste de rede |
| `POST /stt` (PCM 48k stereo) | Whisper transcreve a fala da call |
| `POST /brain` (system/history/user) | Ollama gera a resposta |
| `POST /tts` (texto → wav) | `/voz`, `/falar`, fallback |
| `POST /tts_stream` (parts → PCM 48k) | voz na call em streaming (1º chunk ~0,7s) |

- Tudo autenticado por `X-Worker-Key` (401 sem chave).
- No VPS o `torch`, o `coqui-tts` e o `faster-whisper` **não** são instalados:
  a imagem é pequena (~300MB) e sobe rápido.
- Se o worker cair, a fala cai no fallback `edge-tts` do próprio VPS (voz
  padrão do Antonio) — o bot não fica mudo.

## Custo estimado

VPS 1GB: ~R$20–30/mês. Worker: sua luz de casa. Sem custo de GPU alugada.

# Deadpool — bot de voz no Discord

Bot com a **persona completa do Deadpool** (PT-BR, humor ácido, quebra de quarta parede) que
entra na call, escuta todo mundo, entende a fala, responde pelo cérebro local e **fala com a voz
clonada do Deadpool** (XTTS v2 + pós-processamento de dublagem).

```
Discord (voz) ──► bot.py ──► STT Whisper large-v3-turbo (GPU)
                    │            │
                    │            ▼
                    │       Ollama qwen2.5:3b (cérebro)
                    │            │
                    └──────► TTS XTTS v2 clonado + voice_fx ──► voz na call
```

Modo local (tudo na mesma máquina) ou **híbrido**: o `bot.py` leve roda num VPS e o
`hybrid/worker.py` roda na máquina com GPU em casa, ligados por Tailscale.

## Estrutura

| Caminho | O que é |
|---|---|
| `discord_bot/bot.py` | slash commands (`/entra`, `/sai`, `/chamada`, `/voz`, `/falar`), chat por menção/DM, auto-join |
| `discord_bot/voice_channel.py` | escuta a call (DAVE/E2EE), VAD, transcrição, streaming da resposta |
| `discord_bot/brain.py` | cérebro: Ollama local ou qualquer endpoint OpenAI-compatible |
| `discord_bot/voice.py` | despacho de TTS (XTTS clonado / edge-tts) |
| `discord_bot/remote.py` | cliente HTTP do modo híbrido |
| `discord_bot/persona_deadpool_full.txt` | prompt da persona |
| `clone_tts.py` | XTTS v2 com latentes multi-referência (6 clipes do filme) + `stream()` |
| `voice_fx.py` | EQ/compressor/de-esser/saturação/reflexões — tira o som "de vocoder" |
| `refs/dp_multiref/` | 6 clipes limpos usados como referência de voz (~51s) |
| `dataset/` | 91 clipes de fala do Deadpool separados do vídeo original (~6,4 min) |
| `slice_vocals.py` | gera o dataset a partir do vocal separado (Demucs) |
| `hybrid/` | worker GPU + Dockerfile/compose do bot leve no VPS (`hybrid/README.md`) |

## Requisitos

- Windows/Linux com GPU NVIDIA de ~8 GB (testado em RTX 4060 Ti 8 GB)
- Python 3.11/3.12
- [Ollama](https://ollama.com) com `qwen2.5:3b` (`ollama pull qwen2.5:3b`)
- `ffmpeg` no PATH

## Instalação (modo local)

```bash
cd voz_deadpool
python -m venv .venv
source .venv/Scripts/activate        # Linux: source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install coqui-tts faster-whisper discord.py[voice] PyNaCl aiohttp python-dotenv edge-tts soundfile scipy numpy
pip install davey==0.1.7
pip install "voice-recv-dave @ git+https://github.com/omarthailand2231/voice-recv-dave@bd6e5e956d0ce626e6f7da234890891cba3e9b87"
```

Copie `discord_bot/.env.example` para `discord_bot/.env` e preencha:

| Variável | Descrição |
|---|---|
| `DISCORD_TOKEN` | token do bot (Developer Portal; ative Server Members Intent; Message Content opcional) |
| `LLM_MODE` / `OLLAMA_URL` / `OLLAMA_MODEL` | cérebro local (`ollama`, `http://localhost:11434`, `qwen2.5:3b`) |
| `WHISPER_MODEL` | `large-v3-turbo` |
| `VC_REPLY_ALL` | `1` = responde tudo na call; `0` = só quando chamam o nome (default do repo) |
| `VC_AUTO_JOIN` | `1` = entra sozinho quando alguém entra na call |
| `VOICE_CHANNEL_ID` | canal de voz fixo (opcional) |
| `TTS_SPEED` | velocidade da fala (1.03) |
| `REMOTE_WORKER_URL` / `WORKER_KEY` | só no modo híbrido — deixa vazio no local |

Rode:

```bash
python -u discord_bot/bot.py
```

## Comandos

- `/entra` — entra no canal de voz de quem chamou
- `/sai` — sai da call
- `/chamada` — alterna entre **só quando chamarem** ("Deadpool, ...") e **responde tudo**
- `/voz texto` — gera um áudio com a voz clonada
- `/falar texto` — fala em voz alta na call

## Voz clonada

- Referências: `refs/dp_multiref/clip_*.wav` (6 trechos limpos, 51s). Latentes calculados uma vez
  (`gpt_cond_len=30`, `sound_norm_refs=True`) — similaridade de timbre ~0,52 contra 0,29 do
  clip único anterior.
- Streaming: `clone_tts.stream()` entrega chunks de 24 kHz desde o primeiro ~0,6 s; o worker
  upsampla para 48 kHz com filtro FIR **com estado** entre chunks (`UpSampler2x`) — sem estalos
  nas emendas.
- Pós-processamento (`voice_fx.py`): HPF 65 Hz, shelf +2,5 dB em 160 Hz, corte em 400 Hz,
  presença em 2,6 kHz, corte em 4,3 kHz e shelf −3 dB em 7,5 kHz, de-esser dinâmico, compressor
  2,2:1, saturação `tanh` suave e micro-reflexões de sala (11/19/29 ms).
- Ajustes por env: `CLONE_TEMPERATURE` (0.68), `CLONE_TOP_P` (0.85), `CLONE_REP_PEN` (2.2),
  `CLONE_COND_LEN` (30), `CLONE_REFS` (lista de wavs separada por vírgula).

## Modo híbrido (VPS + GPU em casa)

Veja `hybrid/README.md`. Resumo: suba `hybrid/worker.py` na GPU (`./hybrid/run_worker.sh`),
configure `REMOTE_WORKER_URL` apontando para o IP Tailscale da sua máquina e
`docker compose up -d --build` no VPS.

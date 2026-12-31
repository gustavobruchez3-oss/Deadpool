# Deadpool — bot de voz no Discord

Bot com a **persona completa do Deadpool em modo vida loka** (PT-BR, humor pesado estilo
stand-up de humor negro, palavrão, quebra de quarta parede) que
entra na call, escuta todo mundo, entende a fala, responde pelo cérebro via API
OpenAI-compatible (DeepSeek por padrão) e **fala com a voz clonada do Deadpool**
(XTTS v2 + pós-processamento de dublagem).

```
Discord (voz) ──► bot.py ──► STT Whisper large-v3-turbo (GPU/CPU)
                    │            │
                    │            ▼
                    │       API OpenAI-compatible (DeepSeek, OpenRouter, OpenAI...)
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
| `discord_bot/brain.py` | cérebro: endpoint OpenAI-compatible (DeepSeek por padrão) |
| `discord_bot/voice.py` | despacho de TTS (XTTS clonado / edge-tts), limpeza de áudios antigos |
| `discord_bot/remote.py` | cliente HTTP do modo híbrido (sessão reaproveitada) |
| `discord_bot/persona_deadpool_full.txt` | prompt da persona |
| `clone_tts.py` | XTTS v2 com latentes multi-referência + `stream()` |
| `build_refs.py` | escolhe os melhores clipes do dataset, limpa silêncio e gera `refs/dp_match/` |
| `voice_fx.py` | EQ/compressor/de-esser/saturação/reflexões — tira o som "de vocoder" |
| `refs/dp_match/` | 10 referências limpas e ranqueadas (~70s) — usadas por padrão |
| `refs/dp_multiref/` | conjunto antigo de 6 clipes (~51s), fallback |
| `dataset/` | 91 clipes de fala do Deadpool separados do vídeo original (~6,4 min) |
| `slice_vocals.py` | gera o dataset a partir do vocal separado (Demucs) |
| `hybrid/` | worker GPU + Dockerfile/compose do bot leve no VPS (`hybrid/README.md`) |

## Criar o bot no Discord (Developer Portal)

1. Abra https://discord.com/developers/applications → **New Application** → dê o nome (ex.: Deadpool).
2. Aba **Bot** → **Reset Token** → copie o token para `DISCORD_TOKEN` no `.env`.
   (o token aparece uma vez só; se vazar, resete de novo).
3. Ainda em **Bot**, ative **Server Members Intent**. Se for usar `USE_MESSAGE_CONTENT=1`,
   ative também **Message Content Intent** (os dois precisam estar ligados no portal).
4. Aba **OAuth2 → URL Generator**:
   - Scopes: `bot` e `applications.commands`
   - Bot Permissions: View Channels, Send Messages, Attach Files, Read Message History, Connect, Speak
   - Ou use direto: `https://discord.com/api/oauth2/authorize?client_id=SEU_APP_ID&permissions=3247104&scope=bot%20applications.commands`
5. Abra a URL, escolha seu servidor e autorize. O bot aparece offline até você rodar o
   `bot.py` (local) ou o container no VPS.
6. No Discord, os slash commands (`/entra`, `/sai`, `/chamada`, `/voz`, `/falar`) são
   registrados automaticamente no boot em cada servidor onde o bot está.

Permissões extras: para o bot postar as falas no chat da call ele precisa de Send Messages no
canal de texto escolhido (usa o canal do sistema ou o primeiro canal que ele conseguir ver).
Para receber áudio da call ele precisa de Connect + Speak no canal de voz e do pacote
`discord-ext-voice_recv` + patch `voice-recv-dave` instalados (veja abaixo).

## Requisitos

- Windows/Linux com GPU NVIDIA de ~8 GB (testado em RTX 4060 Ti 8 GB)
- Python 3.11/3.12
- Uma chave de API OpenAI-compatible (DeepSeek, OpenRouter, OpenAI, Groq...)
- `ffmpeg` no PATH

## Instalação (modo local)

```bash
cd Deadpool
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
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | cérebro OpenAI-compatible (padrão: `https://api.deepseek.com/v1`, `deepseek-chat`) |
| `OPENAI_TEMPERATURE` | criatividade da resposta (0.95) |
| `WHISPER_DEVICE` / `WHISPER_MODEL` | `auto`: CUDA com `large-v3-turbo`, cai pra CPU com `small`; pode forçar o modelo em `WHISPER_MODEL` |
| `WHISPER_BEAM_SIZE` | 3 (equilíbrio); 1 = mais rápido, 5 = mais preciso |
| `TTS_MODE` | `xtts` (clonado) ou `edge` (voz padrão) |
| `TTS_SPEED` | velocidade da fala (1.03) |
| `VC_SILENCE` / `VC_MIN_UTTER` | 0.55s de silêncio encerra a fala; 0.4s é o mínimo pra virar utterance |
| `VC_REPLY_ALL` | `1` = responde tudo na call; `0` = só quando chamam o nome (default do repo) |
| `VC_AUTO_JOIN` / `VC_BOOT_JOIN` | `1` = entra sozinho quando alguém entra na call / no boot se já tiver alguém |
| `BOOT_WAIT_S` | espera máxima pelo warmup do worker remoto (90s) |
| `VOICE_CHANNEL_ID` | canal de voz fixo (opcional) |
| `REMOTE_WORKER_URL` / `WORKER_KEY` | só no modo híbrido — deixa vazio no local |

> **Migrando de uma versão antiga:** só existe um cérebro agora — endpoint OpenAI-compatible.
> Coloque `OPENAI_API_KEY` (e opcionalmente `OPENAI_BASE_URL`/`OPENAI_MODEL`) no
> `discord_bot/.env`. No modo híbrido o cérebro roda no worker, então a chave vai no `.env`
> do PC; o `.env.vps` do VPS não precisa dela.

Rode:

```bash
python -u discord_bot/bot.py
# ou: ./start_bot.sh
```

Sem `OPENAI_API_KEY` (e sem worker remoto) o bot falha no boot com mensagem clara em vez de
estourar erro na primeira mensagem.

## Ouvir a voz sem Discord

No PC com GPU e o `.venv` instalado (o mesmo do worker):

```bash
.venv/Scripts/python.exe voz_teste.py
# ou com texto próprio e saída escolhida:
.venv/Scripts/python.exe voz_teste.py "Fala tu, campeão!" testes/minha_amostra.wav
```

Ele gera o WAV com o mesmo pipeline da call (XTTS multi-referência + `voice_fx`) e toca
sozinho no Windows (`VOZ_TESTE_PLAY=0` desliga o autoplay). Depois de subir o bot, dá pra
testar o pipeline completo com `/voz texto` no Discord.

Pra medir o quanto a voz gerada ficou parecida com as referências (cosseno entre embeddings
do locutor; 1.0 = mesma identidade no modelo):

```bash
.venv/Scripts/python.exe voz_teste.py --sim
# imprime: similaridade de locutor (cosseno vs refs): 0.xxx
```

## Comandos

- `/entra` — entra no canal de voz de quem chamou
- `/sai` — sai da call
- `/chamada` — alterna entre **só quando chamarem** ("Deadpool, ...") e **responde tudo**
- `/voz texto` — gera um áudio com a voz clonada
- `/falar texto` — fala em voz alta na call (usa a mesma trava de reprodução das respostas automáticas)
- `!voz texto` — igual ao `/voz`, por chat

## Voz clonada

- Referências padrão: `refs/dp_match/clip_*.wav` — 10 clipes do dataset escolhidos por
  qualidade (fala contínua, 4–11s, sem silêncio sobrando; ~70s no total). O `build_refs.py`
  corta silêncio das pontas, encurta pausas longas, tira rumo abaixo de 55 Hz e normaliza o
  pico; rode de novo se mudar o dataset:
  ```bash
  .venv/Scripts/python.exe build_refs.py --n 10
  ```
  Sem `dp_match`, o `clone_tts.py` cai para `refs/dp_multiref` e depois para `dataset/`.
  Teste local (3 falas curtas, embedding do locutor do XTTS): a similaridade média da voz
  gerada com os clipes `clip_000`/`clip_001` subiu de ~0,35 (refs antigas) para ~0,47
  (refs novas) — mesmo modelo, só trocando as referências.
- Latentes calculados uma vez (`gpt_cond_len=30`, `gpt_cond_chunk_len=6`, `sound_norm_refs=True`);
  o embedding do locutor é a média das 10 referências e o GPT condensa os primeiros 30s de
  fala limpa (antes os clipes com muito silêncio diluíam o timbre).
- Streaming: `clone_tts.stream()` entrega chunks de 24 kHz desde o primeiro ~0,6 s; o worker
  upsampla para 48 kHz com filtro FIR **com estado** entre chunks (`UpSampler2x`) — sem estalos
  nas emendas.
- Pós-processamento (`voice_fx.py`): HPF 65 Hz, shelf +1,5 dB em 150 Hz, corpo +3,5 dB em
  750 Hz, cortes de −1,5 dB em 2,8 kHz e −2,5 dB em 5,5 kHz, shelf −1 dB em 9 kHz, de-esser
  dinâmico acima de 5,5 kHz, compressor 2,2:1 (threshold 0,15), saturação `tanh` suave e
  cauda difusa de sala (8–30 ms). `VOICE_FX=0` desliga tudo (XTTS cru, só para comparar).
- Ajustes por env: `CLONE_TEMPERATURE` (0.68), `CLONE_TOP_P` (0.85), `CLONE_REP_PEN` (2.2),
  `CLONE_COND_LEN` (30), `CLONE_COND_CHUNK_LEN` (6), `CLONE_DEVICE` (`cuda`),
  `CLONE_REF_DIR` (pasta de refs), `CLONE_REFS` (lista de wavs separada por vírgula),
  `CLONE_MODEL_DIR` (pasta local com `model.pth`/`config.json`/`vocab.json` para rodar sem
  baixar do Hugging Face), `VOICE_FX` (1/0).

## Robustez

- **Sink de voz thread-safe**: `write()` (thread de áudio) e o tick de silêncio (event loop)
  usam o mesmo lock — antes dava pra corromper o buffer de fala no meio.
- **Playback serializado**: respostas automáticas e `/falar` usam o mesmo `play_lock`, então
  uma fala não atropela a outra; desconexão/timeout cortam a reprodução em vez de travar.
- **Gatilhos por palavra inteira**: "deadline" não acorda mais o Deadpool por conter "dead".
- **Erros isolados**: falha do LLM, TTS ou upload vira log + resposta curta; tarefa não morre
  calada e o `busy` é sempre liberado.
- **Áudios antigos** de `audio_out/` são apagados após 1h (`VOICE_OUT_TTL`).
- **Whisper** tenta CUDA e cai pra CPU automaticamente (`WHISPER_DEVICE=auto`).
- **Cérebro** com sessão HTTP reaproveitada, timeouts, retry curto em 429/5xx/timeout/rede
  (`OPENAI_RETRIES`, `OPENAI_RETRY_DELAY`), validação de histórico e erro detalhado.
- **TTS_MODE=edge** agora é respeitado também nas respostas automáticas da call no modo local.
- **Resposta mais rápida**: fim de fala em 0.55s (tick de 100ms), post no chat em background
  (não atrasa a fala), worker só é considerado pronto quando Whisper+XTTS terminaram o warmup,
  e o upsampler 24k→48k mantém estado entre frases (sem clique na emenda).
- **Entender melhor a voz**: gate de volume baixo (0.0005 em vez de 0.002) pra voz baixinha
  passar e ser normalizada, corte de silêncio por energia antes do Whisper, prompt com
  "Deadpool/Wade", `large-v3-turbo` automático na GPU e `small` na CPU, `WHISPER_BEAM_SIZE`
  ajustável. Logs mostram `stt=Xs`, tempo do cérebro e tempo total da resposta.

## Modo híbrido (VPS + GPU em casa)

Veja `hybrid/README.md`. Resumo: suba `hybrid/worker.py` na GPU (`./hybrid/run_worker.sh`),
configure `REMOTE_WORKER_URL` apontando para o IP Tailscale da sua máquina e
`docker compose up -d --build` no VPS. O `.env` do PC precisa da `OPENAI_API_KEY`; o VPS não.

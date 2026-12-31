"""Deadpool no Discord — chat, audio sob demanda e voz na call (slash commands)."""
import asyncio
import logging
import os
import sys as _sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
# .env precisa carregar ANTES de importar brain/voice: eles leem env no import.
load_dotenv(ROOT / ".env", override=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("deadpool")
try:
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import discord
from discord import app_commands
from discord.ext import voice_recv

# Discord ligou E2EE (DAVE) em call: sem esse patch o audio recebido chega cifrado.
import voice_recv_dave

voice_recv_dave.install()

import brain
import remote
import voice

SYSTEM = (ROOT / "persona_deadpool_full.txt").read_text(encoding="utf-8")

MAX_HISTORY = 16
MAX_TEXT = int(os.getenv("MAX_TEXT_CHARS", "600"))
TEXT_REPLY_LIMIT = 1900
histories: dict[int, list[dict]] = defaultdict(list)
bridges: dict[int, object] = {}  # guild_id -> VoiceBridge
_join_locks: dict[int, asyncio.Lock] = {}
_chat_locks: dict[int, asyncio.Lock] = {}
_bootstrapped = False

intents = discord.Intents.default()
# O intent privilegiado so e ligado se estiver habilitado no portal (env).
# Sem ele, o Discord ainda entrega o conteudo de DMs e de mensagens que mencionam o bot.
intents.message_content = os.getenv("USE_MESSAGE_CONTENT", "0") == "1"
client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)


def _trim(ch_id: int, user_msg: str, reply: str) -> None:
    h = histories[ch_id]
    h.append({"role": "user", "content": user_msg})
    h.append({"role": "assistant", "content": reply})
    if len(h) > MAX_HISTORY:
        del h[:-MAX_HISTORY]


async def answer(ch_id: int, text: str) -> str:
    reply = await brain.chat(SYSTEM, histories[ch_id], text)
    _trim(ch_id, text, reply)
    return reply


def _default_text_channel(guild: discord.Guild):
    return guild.system_channel or next(
        (c for c in guild.text_channels if c.permissions_for(guild.me).send_messages), None
    )


async def _sync_guild(g: discord.Guild) -> None:
    try:
        tree.copy_global_to(guild=g)
        await tree.sync(guild=g)
    except Exception as e:  # noqa: BLE001
        log.warning("[sync] falhou em %s: %r", g.name, e)


async def _sync_commands() -> None:
    for g in list(client.guilds):
        await _sync_guild(g)
    log.info("slash commands sincronizados")


@client.event
async def on_guild_join(guild: discord.Guild) -> None:
    log.info("entrei no servidor %s", guild.name)
    await _sync_guild(guild)


async def _preload() -> None:
    """Deixa Whisper e XTTS quentes em background pra primeira resposta da call não demorar ~20s."""
    import time

    if remote.enabled():
        t = time.monotonic()
        wait_s = max(5, int(os.getenv("BOOT_WAIT_S", "90")))
        for _ in range(wait_s):
            if await remote.health():
                log.info("[boot] worker remoto pronto em %.1fs", time.monotonic() - t)
                return
            await asyncio.sleep(1)
        log.warning("[boot] worker remoto não ficou pronto em %ss", wait_s)
        return

    def _warm() -> None:
        t = time.monotonic()
        try:
            import voice_channel

            voice_channel.get_whisper()
            log.info("[boot] whisper pronto em %.1fs", time.monotonic() - t)
        except Exception as e:  # noqa: BLE001
            log.warning("[boot] warmup whisper falhou: %r", e)
        if voice.TTS_MODE != "xtts":
            return
        t = time.monotonic()
        try:
            voice.warmup_sync()
            log.info("[boot] xtts pronto em %.1fs", time.monotonic() - t)
        except Exception as e:  # noqa: BLE001
            log.warning("[boot] warmup xtts falhou: %r", e)

    await asyncio.to_thread(_warm)


async def _connect_bridge(guild: discord.Guild, channel, text_channel):
    """Conecta o bot no canal (com lock por guild pra evitar join duplicado)."""
    import voice_channel

    lock = _join_locks.setdefault(guild.id, asyncio.Lock())
    async with lock:
        current = bridges.get(guild.id)
        if current is not None and current.vc.is_connected():
            return current
        vc = await channel.connect(cls=voice_recv.VoiceRecvClient)
        try:
            bridge = voice_channel.VoiceBridge(client, vc, text_channel)
            bridge.start()
        except Exception:
            try:
                await vc.disconnect()
            except Exception:  # noqa: BLE001
                pass
            raise
        bridges[guild.id] = bridge
        return bridge


async def _close_bridge(bridge) -> None:
    vc = getattr(bridge, "vc", None)
    close = getattr(bridge, "close", None)
    if close is not None:
        try:
            await close()
        except Exception as e:  # noqa: BLE001
            log.warning("[vc] erro fechando bridge: %r", e)
    if vc is None:
        return
    try:
        if vc.is_playing():
            vc.stop()
    except Exception as e:  # noqa: BLE001
        log.warning("[vc] erro parando audio: %r", e)
    try:
        if vc.is_connected():
            await vc.disconnect()
    except Exception as e:  # noqa: BLE001
        log.warning("[vc] erro desconectando: %r", e)


@client.event
async def on_ready() -> None:
    global _bootstrapped
    log.info("logado como %s", client.user)
    try:
        await client.change_presence(activity=discord.Game("chutando a quarta parede"))
    except Exception as e:  # noqa: BLE001
        log.warning("presenca falhou: %r", e)
    if _bootstrapped:
        return
    _bootstrapped = True
    asyncio.create_task(_sync_commands())
    asyncio.create_task(_boot_join())


async def _boot_join() -> None:
    # aquece Whisper/XTTS primeiro; só entra na call quando já dá pra responder rápido
    await _preload()
    if os.getenv("VC_BOOT_JOIN", "1") != "1":
        return
    # entra sozinho no boot só se já tiver alguém na call (nunca em call vazia)
    for g in client.guilds:
        current = bridges.get(g.id)
        if current is not None and current.vc.is_connected():
            continue
        target = next((c for c in g.voice_channels if any(not m.bot for m in c.members)), None)
        if target is None:
            continue
        try:
            await _connect_bridge(g, target, _default_text_channel(g))
            log.info("[vc] conectei no boot em %s", target.name)
        except Exception as e:  # noqa: BLE001
            log.warning("[vc] falha no join do boot: %r", e)


async def _join(interaction: discord.Interaction) -> None:
    guild = interaction.guild
    if guild is None:
        await interaction.response.send_message("isso só funciona num servidor, campeão.", ephemeral=True)
        return
    voice_state = getattr(interaction.user, "voice", None)
    if not voice_state or not voice_state.channel:
        await interaction.response.send_message("entra num canal de voz primeiro, cobaia.", ephemeral=True)
        return
    current = bridges.get(guild.id)
    if current is not None and current.vc.is_connected():
        await interaction.response.send_message("já tô na call. usa `/sai` se quiser me mandar embora.", ephemeral=True)
        return

    await interaction.response.defer()
    channel = voice_state.channel
    text_ch = interaction.channel if callable(getattr(interaction.channel, "send", None)) else None
    try:
        await _connect_bridge(guild, channel, text_ch or _default_text_channel(guild))
    except Exception as e:  # noqa: BLE001
        log.warning("[vc] falha no /entra: %r", e)
        await interaction.followup.send("deu ruim pra entrar na call. confere minhas permissões e tenta de novo.")
        return
    await interaction.followup.send(f"bora pro {channel.name}. segura que lá vou eu.")


async def _leave(interaction: discord.Interaction) -> None:
    guild = interaction.guild
    bridge = bridges.pop(guild.id, None) if guild else None
    if not bridge:
        await interaction.response.send_message("não tô em call nenhuma, bobão.", ephemeral=True)
        return
    await interaction.response.defer()
    await _close_bridge(bridge)
    await interaction.followup.send("tô vazando. fui.")


@tree.command(name="entra", description="Deadpool entra no seu canal de voz e começa a escutar")
async def slash_entra(interaction: discord.Interaction) -> None:
    await _join(interaction)


@tree.command(name="sai", description="Deadpool sai do canal de voz")
async def slash_sai(interaction: discord.Interaction) -> None:
    await _leave(interaction)


@tree.command(name="voz", description="Gera um áudio com a voz clonada do Deadpool")
@app_commands.describe(texto="O que o Deadpool deve falar")
async def slash_voz(interaction: discord.Interaction, texto: str) -> None:
    texto = texto.strip()
    if not texto:
        await interaction.response.send_message("manda um texto de verdade, campeão.", ephemeral=True)
        return
    if len(texto) > MAX_TEXT:
        await interaction.response.send_message(
            f"texto grande demais (máx. {MAX_TEXT} caracteres).", ephemeral=True
        )
        return
    await interaction.response.defer(thinking=True)
    try:
        wav = await voice.synthesize(texto, tag=f"i{interaction.id}")
        with open(wav, "rb") as f:
            await interaction.followup.send(file=discord.File(f, filename="deadpool.wav"))
    except Exception as e:  # noqa: BLE001
        log.warning("[voz] /voz falhou: %r", e)
        await interaction.followup.send("me embananei gerando esse áudio. tenta de novo em uns segundos.")


@tree.command(name="falar", description="Deadpool fala em voz alta no canal em que está")
@app_commands.describe(texto="O que o Deadpool deve falar")
async def slash_falar(interaction: discord.Interaction, texto: str) -> None:
    guild = interaction.guild
    bridge = bridges.get(guild.id) if guild else None
    if not bridge or not bridge.vc.is_connected():
        await interaction.response.send_message("não tô em call nenhuma. usa `/entra` antes.", ephemeral=True)
        return
    texto = texto.strip()
    if not texto:
        await interaction.response.send_message("fala alguma coisa, né.", ephemeral=True)
        return
    if len(texto) > MAX_TEXT:
        await interaction.response.send_message(
            f"texto grande demais (máx. {MAX_TEXT} caracteres).", ephemeral=True
        )
        return
    await interaction.response.defer()
    try:
        await bridge.speak(texto)
        await interaction.followup.send("falei.", ephemeral=True)
    except Exception as e:  # noqa: BLE001
        log.warning("[voz] /falar falhou: %r", e)
        await interaction.followup.send("não consegui falar agora. olha o log aí.", ephemeral=True)


TRIGGER_WORDS = ("deadpool", "dedpool", "dead pool", "didi pool", "dédi")


@tree.command(name="chamada", description="Define se o Deadpool responde a tudo na call ou só quando chamam ele")
@app_commands.choices(
    modo=[
        app_commands.Choice(name="só quando chamarem (Deadpool...)", value="so_chamado"),
        app_commands.Choice(name="responde tudo", value="todos"),
    ]
)
async def slash_chamada(interaction: discord.Interaction, modo: app_commands.Choice[str]) -> None:
    import voice_channel

    voice_channel.set_reply_all(modo.value == "todos")
    if modo.value == "todos":
        msg = "agora eu respondo tudo na call. fodam-se."
    else:
        msg = "agora só falo quando me chamarem pelo nome. tipo: `Deadpool, ...`"
    await interaction.response.send_message(msg, ephemeral=True)


@client.event
async def on_message(msg: discord.Message) -> None:
    if msg.author.bot:
        return

    text = msg.content
    for m in msg.mentions:
        text = text.replace(f"<@{m.id}>", "").replace(f"<@!{m.id}>", "")
    text = text.strip()
    where = msg.guild.name if msg.guild else "DM"
    log.info("[msg] %s #%s | %s: %r", where, getattr(msg.channel, "name", "dm"), msg.author, text)

    low = text.lower()
    if low.startswith("!voz"):
        spoken = text[4:].strip()
        if not spoken:
            await msg.reply("manda o texto depois do `!voz`, campeão. tipo: `!voz bom dia, verme`")
            return
        if len(spoken) > MAX_TEXT:
            await msg.reply(f"texto grande demais (máx. {MAX_TEXT} caracteres).")
            return
        try:
            async with msg.channel.typing():
                wav = await voice.synthesize(spoken, tag=f"m{msg.id}")
                with open(wav, "rb") as f:
                    await msg.reply(file=discord.File(f, filename="deadpool.wav"))
        except Exception as e:  # noqa: BLE001
            log.warning("[voz] !voz falhou: %r", e)
            await msg.reply("me embananei gerando esse áudio. tenta de novo em uns segundos.")
        return

    addressed = client.user in msg.mentions or isinstance(msg.channel, discord.DMChannel)
    can_read_all = os.getenv("USE_MESSAGE_CONTENT", "0") == "1"
    if can_read_all:
        if os.getenv("AUTO_ALL", "0") == "1":
            addressed = True
        elif any(w in low for w in TRIGGER_WORDS):
            addressed = True
    if not addressed or not text:
        return

    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT].rsplit(" ", 1)[0] or text[:MAX_TEXT]

    lock = _chat_locks.setdefault(msg.channel.id, asyncio.Lock())
    async with lock:
        async with msg.channel.typing():
            try:
                reply = await answer(msg.channel.id, text)
            except Exception as e:  # noqa: BLE001
                log.warning("[msg] cérebro falhou: %r", e)
                reply = None
        if reply:
            await msg.reply(reply[:TEXT_REPLY_LIMIT])
        else:
            await msg.reply("deu curto-circuito no meu cérebro aqui. tenta de novo em uns segundos.")


@client.event
async def on_voice_state_update(member, before, after) -> None:
    if member.id == client.user.id:
        if after.channel is None and member.guild:
            bridge = bridges.pop(member.guild.id, None)
            if bridge:
                await _close_bridge(bridge)
        return
    # entra sozinho quando alguem entra/troca pra call (ignore mute/deafen)
    if member.bot or after.channel is None or member.guild is None or before.channel == after.channel:
        return
    guild = member.guild
    current = bridges.get(guild.id)
    if (current is not None and current.vc.is_connected()) or os.getenv("VC_AUTO_JOIN", "1") != "1":
        return
    try:
        await _connect_bridge(guild, after.channel, _default_text_channel(guild))
        log.info("[vc] auto-entrei em %s", after.channel.name)
    except Exception as e:  # noqa: BLE001
        log.warning("[vc] falha no auto-join: %r", e)


async def _run() -> None:
    token = os.getenv("DISCORD_TOKEN", "")
    if not token:
        raise SystemExit("DISCORD_TOKEN ausente — coloca no .env")
    if not remote.enabled() and not brain.configured():
        raise SystemExit("OPENAI_API_KEY ausente — coloca no .env (ou configure REMOTE_WORKER_URL)")
    try:
        await client.start(token)
    finally:
        await brain.close()
        await remote.close()


if __name__ == "__main__":
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass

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
histories: dict[int, list[dict]] = defaultdict(list)
bridges: dict[int, object] = {}  # guild_id -> VoiceBridge

intents = discord.Intents.default()
# O intent privilegiado so e ligado se estiver habilitado no portal (env).
# Sem ele, o Discord ainda entrega o conteudo de DMs e de mensagens que mencionam o bot.
intents.message_content = os.getenv("USE_MESSAGE_CONTENT", "0") == "1"
client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)


def trim(ch_id: int, user_msg: str, reply: str) -> None:
    h = histories[ch_id]
    h.append({"role": "user", "content": user_msg})
    h.append({"role": "assistant", "content": reply})
    if len(h) > MAX_HISTORY:
        del h[:-MAX_HISTORY]


async def answer(ch_id: int, text: str) -> str:
    reply = await brain.chat(SYSTEM, histories[ch_id], text)
    trim(ch_id, text, reply)
    return reply


async def _sync_commands() -> None:
    for g in client.guilds:
        try:
            tree.copy_global_to(guild=g)
            await tree.sync(guild=g)
        except Exception as e:
            print(f"[sync] falhou em {g.name}: {e!r}", flush=True)
    print("slash commands sincronizados", flush=True)


async def _preload() -> None:
    """Deixa Whisper e XTTS quentes em background pra primeira resposta da call não demorar ~20s."""
    import time

    if remote.enabled():
        t = time.monotonic()
        for _ in range(60):
            if await remote.health():
                print(f"[boot] worker remoto ok em {time.monotonic() - t:.1f}s", flush=True)
                return
            await asyncio.sleep(1)
        print("[boot] worker remoto nao respondeu em 60s", flush=True)
        return

    def _warm():
        t = time.monotonic()
        try:
            import voice_channel

            voice_channel.get_whisper()
            print(f"[boot] whisper pronto em {time.monotonic() - t:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[boot] warmup whisper falhou: {e!r}", flush=True)
        t = time.monotonic()
        try:
            voice.warmup_sync()
            print(f"[boot] xtts pronto em {time.monotonic() - t:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[boot] warmup xtts falhou: {e!r}", flush=True)

    await asyncio.to_thread(_warm)


@client.event
async def on_ready() -> None:
    print(f"logado como {client.user}", flush=True)
    await client.change_presence(activity=discord.Game("chutando a quarta parede"))
    asyncio.create_task(_sync_commands())
    asyncio.create_task(_boot_join())


async def _boot_join() -> None:
    # aquece Whisper/XTTS primeiro; só entra na call quando já dá pra responder rápido
    await _preload()
    # entra sozinho no boot só se já tiver alguém na call (nunca em call vazia)
    for g in client.guilds:
        if g.id in bridges:
            continue
        target = next((c for c in g.voice_channels if any(not m.bot for m in c.members)), None)
        if target is None:
            continue
        try:
            import voice_channel

            text_ch = g.system_channel or next(
                (c for c in g.text_channels if c.permissions_for(g.me).send_messages), None
            )
            vc = await target.connect(cls=voice_recv.VoiceRecvClient)
            bridge = voice_channel.VoiceBridge(client, vc, text_ch)
            bridge.start()
            bridges[g.id] = bridge
            print(f"[vc] conectei no boot em {target.name}", flush=True)
        except Exception as e:
            print(f"[vc] falha no join do boot: {e!r}", flush=True)


async def _join(interaction: discord.Interaction) -> None:
    import voice_channel

    guild = interaction.guild
    if guild is None:
        await interaction.response.send_message("isso só funciona num servidor, campeão.", ephemeral=True)
        return
    voice_state = getattr(interaction.user, "voice", None)
    if not voice_state or not voice_state.channel:
        await interaction.response.send_message("entra num canal de voz primeiro, cobaia.", ephemeral=True)
        return
    if guild.id in bridges:
        await interaction.response.send_message("já tô na call. usa `/sai` se quiser me mandar embora.", ephemeral=True)
        return

    await interaction.response.defer()
    channel = voice_state.channel
    vc = await channel.connect(cls=voice_recv.VoiceRecvClient)
    bridge = voice_channel.VoiceBridge(client, vc, interaction.channel)
    bridge.start()
    bridges[guild.id] = bridge
    await interaction.followup.send(f"bora pro {channel.name}. segura que lá vou eu.")


async def _leave(interaction: discord.Interaction) -> None:
    guild = interaction.guild
    bridge = bridges.pop(guild.id, None) if guild else None
    if not bridge:
        await interaction.response.send_message("não tô em call nenhuma, bobão.", ephemeral=True)
        return
    await interaction.response.defer()
    try:
        bridge.sink.cleanup()
    except Exception:
        pass
    try:
        if bridge.vc.is_playing():
            bridge.vc.stop()
        await bridge.vc.disconnect()
    except Exception:
        pass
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
    await interaction.response.defer(thinking=True)
    wav = await voice.synthesize(texto, tag=f"i{interaction.id}")
    await interaction.followup.send(file=discord.File(wav, filename="deadpool.wav"))


@tree.command(name="falar", description="Deadpool fala em voz alta no canal em que está")
@app_commands.describe(texto="O que o Deadpool deve falar")
async def slash_falar(interaction: discord.Interaction, texto: str) -> None:
    guild = interaction.guild
    bridge = bridges.get(guild.id) if guild else None
    if not bridge or not bridge.vc.is_connected():
        await interaction.response.send_message("não tô em call nenhuma. usa `/entra` antes.", ephemeral=True)
        return
    await interaction.response.defer()
    wav = await voice.synthesize(texto, tag=f"f{interaction.id}")
    await bridge._play(wav)
    await interaction.followup.send("falei.", ephemeral=True)


TRIGGER_WORDS = ("deadpool", "dedpool", "dead pool", "didi pool", "dédi")


@tree.command(name="chamada", description="Define se o Deadpool responde a tudo na call ou só quando chamam ele")
@app_commands.choices(
    modo=[
        app_commands.Choice(name="só quando chamarem (Deadpool...)", value="so_chamado"),
        app_commands.Choice(name="responde tudo", value="todos"),
    ]
)
async def slash_chamada(interaction: discord.Interaction, modo: app_commands.Choice[str]) -> None:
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
    print(f"[msg] {where} #{getattr(msg.channel, 'name', 'dm')} | {msg.author}: {text!r}", flush=True)

    low = text.lower()
    if low.startswith("!voz"):
        spoken = text[4:].strip()
        if not spoken:
            await msg.reply("manda o texto depois do `!voz`, campeão. tipo: `!voz bom dia, verme`")
            return
        async with msg.channel.typing():
            wav = await voice.synthesize(spoken, tag=f"m{msg.id}")
            await msg.reply(file=discord.File(wav, filename="deadpool.wav"))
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

    async with msg.channel.typing():
        reply = await answer(msg.channel.id, text)
    await msg.reply(reply)


@client.event
async def on_voice_state_update(member, before, after) -> None:
    if member.bot and member.id == client.user.id and after.channel is None and member.guild:
        bridge = bridges.pop(member.guild.id, None)
        if bridge:
            try:
                bridge.sink.cleanup()
            except Exception:
                pass
        return
    # entra sozinho quando alguem entra/troca pra call (ignore mute/deafen)
    if member.bot or after.channel is None or member.guild is None or before.channel == after.channel:
        return
    guild = member.guild
    if guild.id in bridges or os.getenv("VC_AUTO_JOIN", "1") != "1":
        return
    try:
        import voice_channel

        text_ch = guild.system_channel or next(
            (c for c in guild.text_channels if c.permissions_for(guild.me).send_messages), None
        )
        vc = await after.channel.connect(cls=voice_recv.VoiceRecvClient)
        bridge = voice_channel.VoiceBridge(client, vc, text_ch)
        bridge.start()
        bridges[guild.id] = bridge
        print(f"[vc] auto-entrei em {after.channel.name}", flush=True)
    except Exception as e:
        print(f"[vc] falha no auto-join: {e!r}", flush=True)


if __name__ == "__main__":
    token = os.getenv("DISCORD_TOKEN", "")
    if not token:
        raise SystemExit("DISCORD_TOKEN ausente — coloca no .env")
    asyncio.run(client.start(token))

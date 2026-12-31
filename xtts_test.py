"""Teste rápido do XTTS com o pipeline atual (referências de refs/dp_match + voice_fx).

Mantido por compatibilidade; o jeito completo (com autoplay e --sim) é o voz_teste.py.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("COQUI_TOS_AGREED", "1")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

out = ROOT / "testes" / "xtts_deadpool.wav"
out.parent.mkdir(exist_ok=True)

text = sys.argv[1] if len(sys.argv) > 1 else (
    "E aí, verme! Sou eu, o Deadpool, o mercenário mais gostoso desse servidor. "
    "Bom, pelo menos o mais gostoso que eu conheço. Quer que eu fale mais alguma coisa?"
)

import clone_tts

clone_tts.synthesize(text, str(out))
print("OK", out, out.stat().st_size, "bytes")

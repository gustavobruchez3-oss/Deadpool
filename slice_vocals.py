"""Fatia o vocal em clipes limpos de 2-10s para o dataset de voz."""
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "separated" / "htdemucs" / "deadpool_br" / "vocals.wav"
OUT = ROOT / "dataset"
OUT.mkdir(exist_ok=True)
SR = 24000

y, sr = librosa.load(SRC, sr=SR, mono=True)
# VAD simples por RMS: fala isolada, sem música/efeito (já removidos pelo demucs)
frame, hop = int(0.03 * sr), int(0.01 * sr)
rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
thr = max(float(np.percentile(rms, 75)) * 0.25, 1e-4)
voiced = rms > thr
# fecha buracos curtos (<0.35s) e descarta ilhas curtíssimas (<0.25s)
min_gap_f, min_isl_f = int(0.35 / 0.01), int(0.25 / 0.01)
i = 0
while i < len(voiced):
    if not voiced[i]:
        j = i
        while j < len(voiced) and not voiced[j]:
            j += 1
        if i > 0 and j < len(voiced) and (j - i) < min_gap_f:
            voiced[i:j] = True
        i = j
    else:
        i += 1
i = 0
while i < len(voiced):
    if voiced[i]:
        j = i
        while j < len(voiced) and voiced[j]:
            j += 1
        if (j - i) < min_isl_f:
            voiced[i:j] = False
        i = j
    else:
        i += 1

# agrupa em chunks de 2-9s com pausas de 0.15s
chunks, cur_start = [], None
for k, on in enumerate(voiced):
    t = k * 0.01
    if on and cur_start is None:
        cur_start = t
    if (not on) and cur_start is not None:
        if t - cur_start >= 1.2:
            chunks.append((cur_start, t))
        cur_start = None
if cur_start is not None:
    chunks.append((cur_start, len(voiced) * 0.01))

# merge chunks vizinhos enquanto <= 9s
merged = []
for s, e in chunks:
    if merged and e - merged[-1][0] <= 9.5 and s - merged[-1][1] < 0.5:
        merged[-1] = (merged[-1][0], e)
    else:
        merged.append((s, e))

n, total = 0, 0.0
for s, e in merged:
    if e - s < 1.5:
        continue
    a, b = max(0, int((s - 0.12) * SR)), min(len(y), int((e + 0.12) * SR))
    seg = y[a:b]
    if np.sqrt(np.mean(seg ** 2)) < 0.005:
        continue
    seg = seg / max(1e-9, np.max(np.abs(seg))) * 0.9
    sf.write(OUT / f"clip_{n:03d}.wav", seg, SR)
    n += 1
    total += len(seg) / SR

print(f"clips: {n} | total: {total:.1f}s ({total / 60:.1f} min) | media: {total / max(1, n):.1f}s")

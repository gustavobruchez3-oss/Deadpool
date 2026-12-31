"""Seleciona e limpa os melhores clipes do dataset para virarem referências do XTTS.

Gera `refs/dp_match/clip_XXX.wav` (top N por qualidade: fala contínua, duração boa,
sem silêncio sobrando). O `clone_tts.py` usa essa pasta automaticamente se ela existir.

Uso:
    .venv/Scripts/python.exe build_refs.py
    .venv/Scripts/python.exe build_refs.py --n 12 --min-dur 3.5 --out refs/dp_match
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def _frame_rms(x: np.ndarray, sr: int, frame_s: float = 0.02) -> tuple[np.ndarray, int]:
    frame = max(1, int(sr * frame_s))
    n = x.size // frame
    if n < 1:
        return np.zeros(0, dtype=np.float64), frame
    chunks = x[: n * frame].reshape(n, frame)
    return np.sqrt(np.mean(chunks.astype(np.float64) ** 2, axis=1)), frame


def trim_silence(x: np.ndarray, sr: int) -> np.ndarray:
    rms, frame = _frame_rms(x, sr, 0.01)
    if rms.size == 0:
        return x
    thr = max(0.004, float(rms.max()) * 0.05)
    idx = np.where(rms > thr)[0]
    if idx.size == 0:
        return x[:0]
    start = max(0, idx[0] * frame - int(0.05 * sr))
    end = min(x.size, (idx[-1] + 1) * frame + int(0.08 * sr))
    return x[start:end]


def compress_silences(x: np.ndarray, sr: int, min_pause: float = 0.45, keep: float = 0.22) -> np.ndarray:
    """Encurta pausas longas: condicionamento do XTTS aproveita melhor os 30s."""
    rms, frame = _frame_rms(x, sr, 0.02)
    if rms.size < 3:
        return x
    thr = max(0.004, float(rms.max()) * 0.07)
    active = rms > thr
    out: list[np.ndarray] = []
    i = 0
    n = rms.size
    fade = max(1, int(0.005 * sr))
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            out.append(x[i * frame : min(x.size, j * frame)])
            i = j
        else:
            j = i
            while j < n and not active[j]:
                j += 1
            pause = (j - i) * frame
            if pause >= int(min_pause * sr):
                keep_n = int(keep * sr)
                a = i * frame
                b = min(x.size, a + keep_n)
                seq = x[a:b].copy()
                if seq.size > 2 * fade:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
                    seq[:fade] *= ramp
                    seq[-fade:] *= ramp[::-1]
                out.append(seq)
            else:
                out.append(x[i * frame : min(x.size, j * frame)])
            i = j
    if not out:
        return x[:0]
    return np.concatenate(out)


def clean_audio(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float64)
    x = trim_silence(x, sr)
    if x.size == 0:
        return x
    x = compress_silences(x, sr)
    if x.size == 0:
        return x
    # tira rumo abaixo de 55 Hz (não faz parte da voz e atrapalha o embedding)
    if x.size > 512 and sr > 4000:
        sos = butter(2, 55.0 / (sr / 2.0), btype="highpass", output="sos")
        x = sosfiltfilt(sos, x)
    peak = float(np.max(np.abs(x)))
    if peak > 0:
        x = x / peak * 0.9
    return x


def active_ratio(x: np.ndarray, sr: int) -> float:
    rms, _ = _frame_rms(x, sr, 0.02)
    if rms.size == 0:
        return 0.0
    thr = max(0.004, float(rms.max()) * 0.08)
    return float(np.mean(rms > thr))


def score_clip(x: np.ndarray, sr: int) -> float:
    dur = x.size / sr
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    act = active_ratio(x, sr)
    zc = float(np.mean((x[:-1] < 0) != (x[1:] < 0)) * sr) if x.size > 1 else 0.0
    score = min(dur, 8.0) / 8.0 + act * 2.0
    if dur < 3.0:
        score -= 1.5
    elif dur < 3.5:
        score -= 0.4
    if dur > 10.5:
        score -= 0.3
    if rms < 0.06:
        score -= 0.4
    if zc < 1200 or zc > 3300:
        score -= 0.3
    if act < 0.70:
        score -= 0.6
    return score


def build(n: int, min_dur: float, max_dur: float, out_dir: Path, dataset_dir: Path) -> list[tuple[float, str, float, float, float]]:
    clips: list[tuple[float, str, np.ndarray, int, float]] = []
    for p in sorted(dataset_dir.glob("clip_*.wav")):
        try:
            x, sr = sf.read(p, always_2d=False)
        except Exception as e:  # noqa: BLE001
            print(f"[refs] pulei {p.name}: {e!r}")
            continue
        y = clean_audio(x, sr)
        if y.size == 0:
            continue
        dur = y.size / sr
        if dur < min_dur or dur > max_dur:
            continue
        clips.append((score_clip(y, sr), p.stem, y, sr, dur))

    clips.sort(key=lambda c: (-c[0], c[1]))
    chosen = clips[:n]
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("clip_*.wav"):
        if old.stem not in {c[1] for c in chosen}:
            old.unlink()
    report = []
    for score, stem, y, sr, dur in chosen:
        sf.write(out_dir / f"{stem}.wav", y.astype(np.float32), sr)
        report.append((score, stem, dur, active_ratio(y, sr), float(np.sqrt(np.mean(y ** 2)))))
    # ordem importa: o XTTS usa os primeiros 30s para o condicionamento do GPT
    (out_dir / "refs.txt").write_text("\n".join(f"{stem}.wav" for _, stem, _, _, _ in chosen) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Gera referências limpas do XTTS a partir do dataset.")
    ap.add_argument("--n", type=int, default=10, help="quantas referências usar (default 10)")
    ap.add_argument("--min-dur", type=float, default=3.5)
    ap.add_argument("--max-dur", type=float, default=12.0)
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "refs" / "dp_match")
    args = ap.parse_args()

    report = build(args.n, args.min_dur, args.max_dur, args.out, args.dataset)
    if not report:
        raise SystemExit("[refs] nenhum clipe passou nos filtros")
    total = sum(r[2] for r in report)
    print(f"[refs] {len(report)} referências em {args.out} ({total:.1f}s)")
    for score, stem, dur, act, rms in report:
        print(f"  {stem}.wav  score={score:.2f} dur={dur:5.2f}s ativo={act:.2f} rms={rms:.3f}")


if __name__ == "__main__":
    main()

"""Pós-processamento da voz clonada: tira o timbre 'de vocoder' do XTTS.

Cadeia: grave quente (shelf 150Hz), corpo/peito em 750Hz, doma a presença
nasalada (2.8k) e o brilho metálico do vocoder (5.5k), de-esser, compressor
suave, saturação de fita (tanh) e cauda difusa mínima. Streaming-friendly.
"""
import numpy as np
from scipy.signal import butter, firwin, lfilter, sosfilt


class UpSampler2x:
    """Upsample 24k->48k contínuo entre chunks (zero-stuff + FIR com estado)."""

    def __init__(self):
        self.h = (firwin(65, 0.45, window=("kaiser", 7.0)) * 2.0).astype(np.float64)
        self.zi = np.zeros(len(self.h) - 1, dtype=np.float64)
        self.carry = np.zeros(0, dtype=np.float64)

    def process(self, chunk) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64).reshape(-1)
        if self.carry.size:
            x = np.concatenate([self.carry, x])
            self.carry = np.zeros(0, dtype=np.float64)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        if x.size % 2:
            self.carry = x[-1:]
            x = x[:-1]
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        up = np.zeros(x.size * 2, dtype=np.float64)
        up[0::2] = x
        y, self.zi = lfilter(self.h, [1.0], up, zi=self.zi)
        return y.astype(np.float32)


def _shelf(sr: float, freq: float, gain_db: float, low: bool = True, q: float = 0.707) -> np.ndarray:
    a = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * freq / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    sq = 2 * np.sqrt(a) * alpha
    if low:
        b0 = a * ((a + 1) - (a - 1) * cw + sq)
        b1 = 2 * a * ((a - 1) - (a + 1) * cw)
        b2 = a * ((a + 1) - (a - 1) * cw - sq)
        a0 = (a + 1) + (a - 1) * cw + sq
        a1 = -2 * ((a - 1) + (a + 1) * cw)
        a2 = (a + 1) + (a - 1) * cw - sq
    else:
        b0 = a * ((a + 1) + (a - 1) * cw + sq)
        b1 = -2 * a * ((a - 1) + (a + 1) * cw)
        b2 = a * ((a + 1) + (a - 1) * cw - sq)
        a0 = (a + 1) - (a - 1) * cw + sq
        a1 = 2 * ((a - 1) - (a + 1) * cw)
        a2 = (a + 1) - (a - 1) * cw - sq
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


def _peak(sr: float, freq: float, gain_db: float, q: float = 0.9) -> np.ndarray:
    a = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * freq / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    b0 = 1 + alpha * a
    b1 = -2 * cw
    b2 = 1 - alpha * a
    a0 = 1 + alpha / a
    a1 = -2 * cw
    a2 = 1 - alpha / a
    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


def _build_sos(sr: float) -> np.ndarray:
    rows = [
        butter(2, 65.0 / (sr / 2.0), btype="highpass", output="sos")[0],
        # "match EQ": curva média dos 6 clipes reais do Deadpool vs. saída do XTTS
        _shelf(sr, 150.0, 1.5, low=True),
        _peak(sr, 750.0, 3.5, q=0.6),       # corpo/peito que o XTTS não tem
        _peak(sr, 2800.0, -1.5, q=0.9),     # tira presença nasalada
        _peak(sr, 5500.0, -2.5, q=0.8),     # tira o brilho metálico do vocoder
        _shelf(sr, 9000.0, -1.0, low=False),
    ]
    return np.vstack(rows)


class StreamFX:
    def __init__(self, sr: int = 24000):
        self.sr = sr
        self.sos = _build_sos(sr)
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)
        # de-esser: banda alta >5.5k
        self.hi_sos = butter(2, 5500.0 / (sr / 2.0), btype="highpass", output="sos")
        self.hi_zi = np.zeros((self.hi_sos.shape[0], 2), dtype=np.float64)
        # difusão mínima (sala curta, densa e sem pente): 8ms..25ms de cauda suave
        rng = np.random.default_rng(7)
        n_tail = int(0.022 * sr)
        tail = rng.standard_normal(n_tail) * np.exp(-np.linspace(0, 6, n_tail))
        self.ir = np.concatenate([np.zeros(int(0.008 * sr)), tail]) * 0.035
        self.ir[0] = 0.0
        self.ir_zi = np.zeros(len(self.ir) - 1, dtype=np.float64)
        self.env = 0.0
        self.hi_env = 0.0
        self.gain = 1.0
        self.threshold = 0.15
        self.ratio = 2.2
        self.block = max(1, int(sr * 0.01))

    def process(self, chunk) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        y, self.zi = sosfilt(self.sos, x.astype(np.float64), zi=self.zi)

        # de-esser + compressor em blocos de 10ms
        hi, self.hi_zi = sosfilt(self.hi_sos, y, zi=self.hi_zi)
        att = 1.0 - np.exp(-(self.block / self.sr) / 0.008)
        rel = 1.0 - np.exp(-(self.block / self.sr) / 0.12)
        att_hi = 1.0 - np.exp(-(self.block / self.sr) / 0.003)
        rel_hi = 1.0 - np.exp(-(self.block / self.sr) / 0.06)
        out = np.empty_like(y)
        for i in range(0, y.size, self.block):
            seg = y[i : i + self.block]
            pk = float(np.max(np.abs(seg))) if seg.size else 0.0
            if pk > self.env:
                self.env += att * (pk - self.env)
            else:
                self.env += rel * (pk - self.env)
            target = 1.0
            if self.env > self.threshold:
                target = (self.threshold + (self.env - self.threshold) / self.ratio) / self.env
            ramp = np.linspace(self.gain, target, seg.size, dtype=np.float64)
            out[i : i + seg.size] = seg * ramp
            self.gain = target

            hseg = hi[i : i + self.block].copy()
            hpk = float(np.max(np.abs(hseg))) if hseg.size else 0.0
            if hpk > self.hi_env:
                self.hi_env += att_hi * (hpk - self.hi_env)
            else:
                self.hi_env += rel_hi * (hpk - self.hi_env)
            if self.hi_env > 0.035:
                cut = min(0.55, (self.hi_env - 0.035) * 6.0)
                hs = hseg * (1.0 - cut)
                hi[i : i + hseg.size] = hs
                out[i : i + hseg.size] -= hseg - hs

        out *= 1.22
        # saturação MUITO suave: só limita picos e aquece de leve
        out = np.tanh(out * 1.05) / 1.05

        # cauda difusa bem baixa (tira o "seco de laboratório" sem comb filter)
        refl, self.ir_zi = lfilter(self.ir, [1.0], out, zi=self.ir_zi)
        out = out + refl

        peak = float(np.max(np.abs(out)))
        if peak > 0.97:
            out *= 0.97 / peak
        return out.astype(np.float32)


def apply_fx(x, sr: int = 24000) -> np.ndarray:
    y = StreamFX(sr).process(x)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0:
        y = y * (0.92 / peak)
    return y.astype(np.float32)

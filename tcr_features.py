#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Caracteristiques video (phase demodulee PM) pour la detection TCR.

Le spectre RF moyenne (2048 points) ne permet pas de resoudre les tons
mineurs Intelsat/COMSAT tres basse frequence (3968 Hz, 283.45 Hz et 35.4 Hz) :
a Fs = 500 kHz - 1 MHz, un canal FFT de 2048 points a une resolution de
244 a 488 Hz. La phase demodulee du signal (spectre video) conserve en revanche
toute la duree d'integration et permet de resoudre ces tons.

Ce module produit un spectre video sur une grille logarithmique en frequence
(de 10 Hz a 120 kHz) : la resolution relative est suffisante pour distinguer
35.4 Hz de 283.45 Hz et d'un courant continu, tout en conservant la structure
du lobe TM autour de 50-80 kHz utile a l'estimation du debit symbole.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import windows as sig_windows

VIDEO_F_MIN_HZ = 10.0
VIDEO_F_MAX_HZ = 120_000.0
# Grille hybride : la moitie basse (10 Hz - 30 kHz) est logarithmique pour
# resoudre les tons mineurs Intelsat (35.4 Hz, 283.45 Hz, 3968 Hz) avec une
# resolution relative constante ; la moitie haute (30 - 120 kHz) est lineaire
# (pas d'environ 88 Hz) pour resoudre le lobe TM (sous-porteuse 50-80 kHz,
# largeur +/-Rs ou +/-2*Rs) et permettre l'estimation du debit continu meme a
# 500 bauds.
VIDEO_N_BINS = 2048
VIDEO_LOG_SPLIT_HZ = 30_000.0
# Resolution du spectrogramme video : 65536 points a Fs = 1 MHz
# donnent 15.3 Hz de resolution, suffisants pour un ton a 35.4 Hz lorsque la
# duree d'integration le permet.
VIDEO_FFT_MAX = 65_536


def log_frequency_grid(
    n_bins: int = VIDEO_N_BINS,
    f_min_hz: float = VIDEO_F_MIN_HZ,
    f_max_hz: float = VIDEO_F_MAX_HZ,
    split_hz: float = VIDEO_LOG_SPLIT_HZ,
) -> np.ndarray:
    """Grille hybride log/lineaire en frequence (Hz), strictement croissante."""
    n = int(n_bins)
    if n < 4:
        return np.geomspace(float(f_min_hz), float(f_max_hz), max(2, n))
    split = float(min(max(split_hz, f_min_hz * 1.01), f_max_hz * 0.99))
    n_low = max(2, n // 2)
    n_high = n - n_low
    low = np.geomspace(float(f_min_hz), split, n_low)
    # Pas de doublon a la jonction : on demarre juste au-dessus de split.
    high = np.linspace(split, float(f_max_hz), n_high + 1)[1:]
    return np.concatenate([low, high]).astype(np.float64)


def detrend_phase(phase: np.ndarray, mode: str = "linear") -> np.ndarray:
    """Retire moyenne et pente lineaire d'une phase (sans depliement)."""
    ph = np.asarray(phase, dtype=np.float64)
    n = len(ph)
    if n > 1 and mode == "linear":
        t = np.arange(n, dtype=np.float64)
        tm = t.mean()
        pm = ph.mean()
        dt = t - tm
        dp = ph - pm
        slope = float(np.dot(dt, dp) / np.dot(dt, dt))
        return dp - slope * dt
    if mode != "none":
        return ph - ph.mean()
    return ph


def video_psd_db(
    phase: np.ndarray,
    fs: float,
    n_bins: int = VIDEO_N_BINS,
    f_min_hz: float = VIDEO_F_MIN_HZ,
    f_max_hz: float = VIDEO_F_MAX_HZ,
    fft_max: int = VIDEO_FFT_MAX,
) -> np.ndarray:
    """Spectre video moyenne en dB reinterpole sur la grille log.

    Une moyenne de periodogrammes de Welch (recouvrement 50 %) est utilisee
    lorsque le signal est assez long. La resolution est celle d'une FFT de
    ``min(fft_max, N)`` points, soit 15-30 Hz pour les durees usuelles, ce qui
    permet de localiser les tons mineurs Intelsat jusqu'a 35.4 Hz.
    """
    v = detrend_phase(np.asarray(phase, dtype=np.float64))
    n = len(v)
    if n < 8:
        raise ValueError("Signal video trop court pour un spectre.")
    # plus grande puissance de 2 <= min(n, fft_max)
    limit = int(min(n, max(16, int(fft_max))))
    nfft = 1 << (limit.bit_length() - 1)
    if nfft < 16:
        nfft = n
    win = sig_windows.hann(nfft, sym=False)
    scale = 2.0 / (float(fs) * float(np.sum(win**2)))
    step = max(1, nfft // 2)
    starts = list(range(0, n - nfft + 1, step))
    if not starts:
        starts = [0]
    psd = np.zeros(nfft // 2 + 1, dtype=np.float64)
    for start in starts:
        seg = v[start : start + nfft]
        if len(seg) < nfft:
            seg = np.pad(seg, (0, nfft - len(seg)))
        spec = np.fft.rfft(seg * win)
        psd += spec.real**2 + spec.imag**2
    psd /= max(1, len(starts))
    psd *= scale
    if psd.size:
        psd[0] *= 0.5
        if nfft % 2 == 0:
            psd[-1] *= 0.5
    psd_db = 10.0 * np.log10(psd + 1e-30)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    grid = log_frequency_grid(n_bins, f_min_hz, f_max_hz)
    return np.interp(grid, freqs, psd_db).astype(np.float32)


def video_feature_from_phase(
    phase: np.ndarray,
    fs: float,
    n_bins: int = VIDEO_N_BINS,
    f_min_hz: float = VIDEO_F_MIN_HZ,
    f_max_hz: float = VIDEO_F_MAX_HZ,
    fft_max: int = VIDEO_FFT_MAX,
) -> np.ndarray:
    """Spectre video en dB sur grille log a partir de la phase demodulee."""
    return video_psd_db(
        phase,
        fs,
        n_bins=n_bins,
        f_min_hz=f_min_hz,
        f_max_hz=f_max_hz,
        fft_max=fft_max,
    )


def video_feature_from_iq(
    iq: np.ndarray,
    fs: float,
    f_carrier_hz: float,
    phase0_rad: float = 0.0,
    n_bins: int = VIDEO_N_BINS,
    f_min_hz: float = VIDEO_F_MIN_HZ,
    f_max_hz: float = VIDEO_F_MAX_HZ,
    fft_max: int = VIDEO_FFT_MAX,
) -> np.ndarray:
    """Transposition analytique (sans PLL) puis spectre video.

    Utilise pour la generation des jeux d'entrainement ou la frequence et la
    phase de la porteuse sont connues exactement. La demodulation s'appuie sur
    ``np.angle`` principal (sans ``np.unwrap``) et le detrending lineaire, comme
    dans ``tcr_pll.pm_demodulate`` : les glissements de cycle sont evites.
    """
    x = np.asarray(iq, dtype=np.complex128)
    n = len(x)
    t = np.arange(n, dtype=np.float64) / float(fs)
    baseband = x * np.exp(
        -1j * (2.0 * math.pi * float(f_carrier_hz) * t + float(phase0_rad))
    )
    phase = np.angle(baseband)
    return video_feature_from_phase(
        phase,
        fs,
        n_bins=n_bins,
        f_min_hz=f_min_hz,
        f_max_hz=f_max_hz,
        fft_max=fft_max,
    )

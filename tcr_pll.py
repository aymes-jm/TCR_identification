#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recuperation de porteuse par PLL et démodulation PM (spectre vidéo).

Chaine appliquée lorsqu'une porteuse est détectée :
1. transposition en bande de base par une PLL du 2e ordre initialisée avec la
   fréquence estimée par le réseau ;
2. démodulation PM par extraction de la phase instantanée du signal en bande
   de base ;
3. calcul du spectre vidéo (densité spectrale du signal démodulé).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tcr_sim import sig_windows


def pll_downconvert(
    iq: np.ndarray,
    fs: float,
    f_init_hz: float,
    loop_hz: float = 300.0,
    damping: float = 0.707,
) -> tuple[np.ndarray, dict[str, float]]:
    """Transpose le signal IQ en bande de base avec une PLL du 2e ordre.

    La porteuse est suivie par un NCO dont la fréquence est initialisée à
    ``f_init_hz`` (estimation du réseau). La bande passante de boucle est
    choisie très inférieure aux fréquences de modulation (TM ~65 kHz, ton
    majeur ~100 kHz, ton mineur ~20 kHz) afin que la PLL suive uniquement la
    porteuse et non la modulation PM.

    Retourne ``(bande_base, info)`` où ``bande_base`` est complexe et
    ``info`` contient la fréquence initiale/finale de la PLL.
    """
    iq = np.asarray(iq, dtype=np.complex128)
    n = len(iq)
    if n == 0:
        raise ValueError("Signal IQ vide.")
    fs = float(fs)
    if fs <= 0:
        raise ValueError("Fréquence d'échantillonnage invalide.")

    wn = 2.0 * math.pi * float(loop_hz) / fs
    kp = 2.0 * float(damping) * wn
    ki = wn * wn
    omega = 2.0 * math.pi * float(f_init_hz) / fs
    theta = 0.0
    two_pi = 2.0 * math.pi
    pi = math.pi

    # Boucle PLL échantillon par échantillon (NCO + détecteur de phase + filtre).
    zi = iq.real.tolist()
    zq = iq.imag.tolist()
    out_r = [0.0] * n
    out_i = [0.0] * n
    cos = math.cos
    sin = math.sin
    atan2 = math.atan2

    for k in range(n):
        c = cos(theta)
        s = sin(theta)
        xr = zi[k]
        xi = zq[k]
        # Mélange avec exp(-j theta) : signal ramené en bande de base
        mr = xr * c + xi * s
        mi = xi * c - xr * s
        out_r[k] = mr
        out_i[k] = mi
        # Détecteur de phase (erreur entre phase du signal et phase du NCO)
        err = atan2(mi, mr)
        # Filtre de boucle proportionnel + intégral
        theta += omega + kp * err
        omega += ki * err
        if theta > pi:
            theta -= two_pi
        elif theta < -pi:
            theta += two_pi

    baseband = np.asarray(out_r, dtype=np.float64) + 1j * np.asarray(out_i, dtype=np.float64)
    info = {
        "f_init_hz": float(f_init_hz),
        "f_final_hz": float(omega * fs / (2.0 * math.pi)),
        "loop_hz": float(loop_hz),
        "damping": float(damping),
    }
    return baseband.astype(np.complex64), info


def pm_demodulate(baseband: np.ndarray, detrend: str = "linear") -> np.ndarray:
    """Démodulation PM : phase instantanée dépliée du signal en bande de base.

    La phase est débarrassée de sa valeur moyenne et d'une éventuelle rampe
    résiduelle (désaccord de fréquence très lent) afin que le spectre vidéo ne
    soit pas dominé par une composante continue.
    """
    bb = np.asarray(baseband, dtype=np.complex128)
    phase = np.unwrap(np.angle(bb)).astype(np.float64)
    n = len(phase)
    if n > 1 and detrend == "linear":
        t = np.arange(n, dtype=np.float64)
        tm = t.mean()
        pm = phase.mean()
        dt = t - tm
        dp = phase - pm
        slope = float(np.dot(dt, dp) / np.dot(dt, dt))
        phase = dp - slope * dt
    elif detrend != "none":
        phase = phase - phase.mean()
    return phase


def video_spectrum(
    video: np.ndarray,
    fs: float,
    n_fft: int = 8192,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Spectre vidéo unilatéral (0 .. fs/2) par moyenne de périodogrammes.

    Retourne ``(frequences_hz, densite_dB)``.
    """
    v = np.asarray(video, dtype=np.float64)
    n = len(v)
    if n < 4:
        raise ValueError("Signal vidéo trop court pour un spectre.")
    nfft = int(min(int(n_fft), n))
    # puissance de 2 inférieure ou égale pour la FFT
    if nfft < 16:
        nfft = n
    overlap = float(np.clip(overlap, 0.0, 0.95))
    step = max(1, int(nfft * (1.0 - overlap)))
    win = sig_windows.hann(nfft, sym=False)
    scale = 2.0 / (float(fs) * float(np.sum(win**2)))
    starts = list(range(0, n - nfft + 1, step))
    if not starts:
        starts = [0]
    psd = np.zeros(nfft // 2 + 1, dtype=np.float64)
    for start in starts:
        seg = v[start : start + nfft]
        if len(seg) < nfft:
            seg = np.pad(seg, (0, nfft - len(seg)))
        spec = np.fft.rfft(seg * win)
        psd += (spec.real**2 + spec.imag**2)
    psd /= max(1, len(starts))
    psd *= scale
    if psd.size:
        psd[0] *= 0.5
        if nfft % 2 == 0:
            psd[-1] *= 0.5
    psd_db = 10.0 * np.log10(psd + 1e-30)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    return freqs.astype(np.float64), psd_db.astype(np.float64)


def compute_video_spectrum(
    iq: np.ndarray,
    fs: float,
    f_init_hz: float,
    loop_hz: float = 300.0,
    n_fft: int = 8192,
    skip_samples: int | None = None,
) -> dict[str, Any]:
    """Chaine complète PLL -> démodulation PM -> spectre vidéo."""
    baseband, pll_info = pll_downconvert(
        iq, fs, f_init_hz, loop_hz=loop_hz
    )
    n = len(baseband)
    if skip_samples is None:
        skip = min(4096, n // 8)
    else:
        skip = max(0, min(int(skip_samples), max(0, n - 4)))
    bb = baseband[skip:]
    video = pm_demodulate(bb)
    freqs, psd_db = video_spectrum(video, fs, n_fft=n_fft)
    return {
        "freqs_hz": freqs,
        "psd_db": psd_db,
        "video": video,
        "baseband": bb,
        "pll": pll_info,
        "skipped_samples": int(skip),
    }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recuperation de porteuse par PLL et démodulation PM (spectre vidéo).

Chaine appliquée lorsqu'une porteuse est détectée :
1. estimation du reliquat central de porteuse par FFT : fréquence fine et phase
   initiale à t=0 (mesurée sur les premiers échantillons) ;
2. transposition en bande de base par une PLL du 2e ordre initialisée avec cette
   fréquence et cette phase, ce qui supprime le transitoire d'accrochage ;
3. démodulation PM par extraction de la phase instantanée principale du signal
   en bande de base (sans dépliement : la déviation PM reste inférieure à pi et
   ``np.unwrap`` provoquait des glissements de cycle, source d'une remontée de
   bruit basse fréquence en 1/f^n) ;
4. calcul du spectre vidéo (densité spectrale du signal démodulé).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from tcr_features import (
    VIDEO_F_MAX_HZ,
    VIDEO_F_MIN_HZ,
    VIDEO_N_BINS,
    detrend_phase,
    video_feature_from_phase,
)
from tcr_sim import sig_windows

# Bandes de boucle 2BL proposees pour l'etude (Hz). La valeur par defaut
# retenue est 100 Hz : elle preserve les tons mineurs Intelsat jusqu'a
# 35.4 Hz tout en suivant le reliquat de porteuse.
PLL_TWO_BL_CHOICES_HZ = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
PLL_DEFAULT_TWO_BL_HZ = 100.0


def two_bl_to_natural_hz(two_bl_hz: float, damping: float = 0.707) -> float:
    """Convertit la bande de boucle 2BL (Hz) en frequence naturelle f_n (Hz).

    Pour le filtre de boucle proportionnel-integral utilise ici, la bande
    equivalente unilaterale vaut B_L = pi*f_n*(zeta + 1/(4*zeta)), soit
    2*B_L = 2*pi*f_n*(zeta + 1/(4*zeta)). Pour zeta = 0.707, 2BL = 6.664*f_n.
    """
    zeta = float(damping)
    factor = 2.0 * math.pi * (zeta + 1.0 / (4.0 * zeta))
    return float(two_bl_hz) / factor


def natural_to_two_bl_hz(loop_hz: float, damping: float = 0.707) -> float:
    """Inverse de ``two_bl_to_natural_hz``."""
    zeta = float(damping)
    return float(loop_hz) * 2.0 * math.pi * (zeta + 1.0 / (4.0 * zeta))


def loop_attenuation_at_frequency(
    f_hz: float, two_bl_hz: float, damping: float = 0.707
) -> float:
    """Gain |1 - H(j2*pi*f)| du residu de phase pour un ton a ``f_hz``.

    1 = ton intact dans le spectre video, 0 = ton absorbe par la PLL.
    """
    fn = two_bl_to_natural_hz(two_bl_hz, damping)
    if fn <= 0:
        return 1.0
    x = float(f_hz) / fn
    # 1 - H(s) = s^2 / (s^2 + 2*zeta*wn*s + wn^2), avec s = j*wn*x.
    num = -x * x
    den_r = 1.0 - x * x
    den_i = 2.0 * float(damping) * x
    den = math.hypot(den_r, den_i)
    return abs(num) / max(den, 1e-30)


def estimate_residual_carrier(
    iq: np.ndarray,
    fs: float,
    f_est_hz: float,
    search_hz: float = 5_000.0,
    phase_segment_samples: int = 8_192,
    max_fft_samples: int = 1 << 20,
) -> dict[str, float]:
    """Mesure fréquence fine et phase initiale du reliquat de porteuse par FFT.

    La fréquence est raffinée par interpolation parabolique du pic de la FFT
    (fenêtre de Hann) autour de l'estimation du réseau. La phase est ensuite
    mesurée par un coefficient DFT exact à cette fréquence raffinée, sur les
    premiers échantillons du signal : c'est la phase du signal à t=0, celle
    qu'il faut donner au NCO pour démarrer en phase avec la porteuse.

    Retourne un dictionnaire avec ``f_refined_hz``, ``phase_rad`` (dans
    [-pi, pi]), ``amplitude``, ``phase_segment_samples`` et ``f_network_hz``.
    """
    x = np.asarray(iq, dtype=np.complex128)
    n = len(x)
    fs = float(fs)
    f_est_hz = float(f_est_hz)
    out: dict[str, float] = {
        "f_network_hz": f_est_hz,
        "f_refined_hz": f_est_hz,
        "phase_rad": 0.0,
        "amplitude": 0.0,
        "phase_segment_samples": 0.0,
    }
    if n < 16 or fs <= 0:
        return out

    # --- Fréquence fine : FFT du début du signal (longueur bornée) ----------
    m = int(min(n, max_fft_samples))
    seg = x[:m]
    win = sig_windows.hann(m, sym=False)
    nfft = 1 << int(math.ceil(math.log2(m)))
    spec = np.fft.fft(seg * win, n=nfft)
    freqs = np.fft.fftfreq(nfft, d=1.0 / fs)
    df = float(freqs[1] - freqs[0])
    mask = np.abs(freqs - f_est_hz) <= max(float(search_hz), 2.0 * df)
    idx = np.where(mask)[0]
    if idx.size == 0:
        idx = np.asarray([int(np.argmin(np.abs(freqs - f_est_hz)))])
    k = int(idx[int(np.argmax(np.abs(spec[idx])))])

    # Interpolation parabolique du logarithme du module (sub-bin).
    km = (k - 1) % nfft
    kp = (k + 1) % nfft
    y0 = math.log(float(np.abs(spec[km])) + 1e-30)
    y1 = math.log(float(np.abs(spec[k])) + 1e-30)
    y2 = math.log(float(np.abs(spec[kp])) + 1e-30)
    den = y0 - 2.0 * y1 + y2
    delta = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
    # Interpolation parabolique standard : le sommet reste dans le bin voisin.
    delta = max(-0.5, min(0.5, float(delta)))
    f_refined = float(freqs[k] + delta * df)
    if (
        not np.isfinite(f_refined)
        or abs(f_refined - f_est_hz) > max(search_hz, 2.0 * df) + df
    ):
        f_refined = f_est_hz

    # --- Phase initiale à t=0 : coefficient DFT exact à f_refined -----------
    p = int(max(16, min(n, phase_segment_samples)))
    xs = x[:p]
    t = np.arange(p, dtype=np.float64) / fs
    w = sig_windows.hann(p, sym=False)
    coeff = np.sum(w * xs * np.exp(-2j * math.pi * f_refined * t))
    phase = float(np.angle(coeff))
    amp = float(np.abs(coeff) / max(float(np.sum(w)), 1e-12))

    out.update(
        {
            "f_refined_hz": f_refined,
            "phase_rad": phase,
            "amplitude": amp,
            "phase_segment_samples": float(p),
        }
    )
    return out


def pll_downconvert(
    iq: np.ndarray,
    fs: float,
    f_init_hz: float,
    loop_hz: float = 300.0,
    damping: float = 0.707,
    phi_init_rad: float = 0.0,
    two_bl_hz: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Transpose le signal IQ en bande de base avec une PLL du 2e ordre.

    La porteuse est suivie par un NCO dont la fréquence est initialisée à
    ``f_init_hz`` (estimation fine par FFT) et la phase à ``phi_init_rad``
    (phase du reliquat de porteuse à t=0). La bande passante de boucle est
    choisie très inférieure aux fréquences de modulation (TM ~65 kHz, ton
    majeur ~100 kHz, ton mineur ~20 kHz) afin que la PLL suive uniquement la
    porteuse et non la modulation PM.

    Retourne ``(bande_base, info)`` où ``bande_base`` est complexe et
    ``info`` contient les fréquences initiale/finale et la phase initiale.
    """
    iq = np.asarray(iq, dtype=np.complex128)
    n = len(iq)
    if n == 0:
        raise ValueError("Signal IQ vide.")
    fs = float(fs)
    if fs <= 0:
        raise ValueError("Fréquence d'échantillonnage invalide.")

    if two_bl_hz is not None:
        loop_hz = two_bl_to_natural_hz(two_bl_hz, damping)
    wn = 2.0 * math.pi * float(loop_hz) / fs
    kp = 2.0 * float(damping) * wn
    ki = wn * wn
    omega = 2.0 * math.pi * float(f_init_hz) / fs
    two_pi = 2.0 * math.pi
    pi = math.pi
    theta = (float(phi_init_rad) + pi) % two_pi - pi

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
        "two_bl_hz": float(natural_to_two_bl_hz(loop_hz, damping)),
        "damping": float(damping),
        "phase_init_rad": float(phi_init_rad),
    }
    return baseband.astype(np.complex64), info


def pm_demodulate(
    baseband: np.ndarray,
    detrend: str = "linear",
    unwrap: bool = False,
) -> np.ndarray:
    """Démodulation PM : phase instantanée du signal en bande de base.

    La phase est extraite directement par ``np.angle`` (phase principale dans
    ``(-pi, pi]``). Pour les signaux TCR, la déviation totale de phase vaut au
    plus ``m_TM + m_maj + m_min <= 3.1 rad < pi`` : la phase principale est donc
    exacte et un dépliement est inutile.

    Ne pas déplier est important : les sauts de phase légitimes entre deux
    échantillons (transitions BPSK de la TM, pente rapide des tons à faible
    ``Fs``, bruit) peuvent dépasser ``pi``. ``np.unwrap`` les interprète alors
    comme des franchissements de la coupure ``+/-pi`` et ajoute ou retire
    ``2*pi`` : ce sont des glissements de cycle. Leur accumulation constitue
    une dérive en marches basse fréquence dont le spectre vidéo remonte vers
    0 Hz en ``1/f^n`` (faux pied de porteuse). ``unwrap=True`` reste disponible
    pour un signal dont la déviation de phase excéderait réellement ``pi``.

    La phase est ensuite débarrassée de sa valeur moyenne et d'une éventuelle
    rampe résiduelle (désaccord de fréquence très lent) afin que le spectre
    vidéo ne soit pas dominé par une composante continue.
    """
    bb = np.asarray(baseband, dtype=np.complex128)
    phase = np.angle(bb).astype(np.float64)
    if unwrap:
        phase = np.unwrap(phase)
    return detrend_phase(phase, mode=detrend)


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
    refine_with_fft: bool = True,
    phase_segment_samples: int = 8192,
    search_hz: float = 5000.0,
    two_bl_hz: float | None = None,
) -> dict[str, Any]:
    """Chaine complète estimation FFT -> PLL -> démodulation PM -> spectre vidéo.

    La PLL est initialisée avec la fréquence fine et la phase du reliquat de
    porteuse mesurées par FFT. Le transitoire d'accrochage étant supprimé, le
    nombre d'échantillons ignorés au début est réduit (1024 au plus, au lieu de
    4096) tout en restant prudent vis-à-vis du filtre de boucle.
    """
    if refine_with_fft:
        estimate = estimate_residual_carrier(
            iq,
            fs,
            f_init_hz,
            search_hz=search_hz,
            phase_segment_samples=phase_segment_samples,
        )
        f_pll = float(estimate["f_refined_hz"])
        phi_pll = float(estimate["phase_rad"])
    else:
        estimate = {
            "f_network_hz": float(f_init_hz),
            "f_refined_hz": float(f_init_hz),
            "phase_rad": 0.0,
            "amplitude": 0.0,
            "phase_segment_samples": 0.0,
        }
        f_pll = float(f_init_hz)
        phi_pll = 0.0

    baseband, pll_info = pll_downconvert(
        iq,
        fs,
        f_pll,
        loop_hz=loop_hz,
        phi_init_rad=phi_pll,
        two_bl_hz=two_bl_hz,
    )
    pll_info.update(
        {
            "f_network_hz": float(f_init_hz),
            "f_fft_hz": float(estimate["f_refined_hz"]),
            "phase_init_deg": float(math.degrees(phi_pll)),
            "phase_segment_samples": float(estimate["phase_segment_samples"]),
            "carrier_amplitude": float(estimate["amplitude"]),
            "fft_refined": bool(refine_with_fft),
        }
    )
    n = len(baseband)
    if skip_samples is None:
        # L'initialisation fréquence+phase supprime le transitoire principal ;
        # on ne garde qu'une marge courte pour le filtre de boucle.
        skip = min(1024, n // 16)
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
        "carrier_estimate": estimate,
        "skipped_samples": int(skip),
    }


def compute_video_feature(
    iq: np.ndarray,
    fs: float,
    f_init_hz: float,
    two_bl_hz: float = PLL_DEFAULT_TWO_BL_HZ,
    n_bins: int = VIDEO_N_BINS,
    f_min_hz: float = VIDEO_F_MIN_HZ,
    f_max_hz: float = VIDEO_F_MAX_HZ,
    n_fft: int = 8192,
    skip_samples: int | None = None,
    refine_with_fft: bool = True,
    phase_segment_samples: int = 8192,
    search_hz: float = 5000.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Chaine PLL -> demodulation PM -> spectre video sur grille log.

    Retourne ``(video_db, info)`` ou ``video_db`` a la forme ``(n_bins,)`` et
    ``info`` contient les informations PLL (dont ``f_init_hz``, ``f_final_hz``
    et ``two_bl_hz``).
    """
    if refine_with_fft:
        estimate = estimate_residual_carrier(
            iq,
            fs,
            f_init_hz,
            search_hz=search_hz,
            phase_segment_samples=phase_segment_samples,
        )
        f_pll = float(estimate["f_refined_hz"])
        phi_pll = float(estimate["phase_rad"])
    else:
        estimate = {
            "f_network_hz": float(f_init_hz),
            "f_refined_hz": float(f_init_hz),
            "phase_rad": 0.0,
            "amplitude": 0.0,
            "phase_segment_samples": 0.0,
        }
        f_pll = float(f_init_hz)
        phi_pll = 0.0
    baseband, pll_info = pll_downconvert(
        iq, fs, f_pll, phi_init_rad=phi_pll, two_bl_hz=two_bl_hz
    )
    n = len(baseband)
    if skip_samples is None:
        skip = min(1024, n // 16)
    else:
        skip = max(0, min(int(skip_samples), max(0, n - 4)))
    bb = baseband[skip:]
    phase = pm_demodulate(bb)
    video_db = video_feature_from_phase(
        phase,
        fs,
        n_bins=n_bins,
        f_min_hz=f_min_hz,
        f_max_hz=f_max_hz,
    )
    pll_info.update(
        {
            "f_network_hz": float(f_init_hz),
            "f_fft_hz": float(estimate["f_refined_hz"]),
            "phase_init_deg": float(math.degrees(phi_pll)),
            "phase_segment_samples": float(estimate["phase_segment_samples"]),
            "carrier_amplitude": float(estimate["amplitude"]),
            "fft_refined": bool(refine_with_fft),
            "skipped_samples": int(skip),
        }
    )
    return video_db, {
        "pll": pll_info,
        "carrier_estimate": estimate,
        "skipped_samples": int(skip),
    }

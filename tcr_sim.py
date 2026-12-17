#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simulateur de signaux TCR de type ESA/PCSS.

Le signal genere est un signal PM (phase modulation) complexe en bande de base :

    s(t) = exp(j * [2*pi*f_off*t + phi0
                    + m_tm  * d(t) * cos(2*pi*f_tm*t  + phi_tm)
                    + m_maj          * cos(2*pi*f_maj*t + phi_maj)
                    + m_min          * cos(2*pi*f_min*t + phi_min + beta*sq(t))])

avec :
  - d(t) la telemetrie a +/-1 au rythme Rs, codee en NRZ-L (niveau), NRZ-M
    (marque : transition sur bit 1) ou SP-L (split-phase / Manchester : une
    transition au milieu de chaque bit),
  - f_tm la sous-porteuse TM (65.536 kHz nominal),
  - f_maj le ton majeur (100 kHz nominal),
  - f_min le ton mineur (20 kHz nominal),
  - f_off l'offset de la porteuse globale (+/-50 kHz).

Hypothese d'unite : la specification indique "65536 kHz" pour la sous-porteuse
TM ; compte tenu des rythmes symbole (32768, 16384, ... bauds) et des autres
tones (100 kHz, 20 kHz), il s'agit necessairement de 65536 Hz. Cette valeur est
utilisee ici (constante TM_SUBCARRIER_HZ).

Le script produit, pour chaque signal, le spectre de puissance moyenne (Welch,
FFT de n_fft points, moyenne sur n_avg salves) en dB, ainsi que les labels
(existence, indices de modulation, frequences absolues en bande de base, debit
symbole, SNR). Il peut aussi exporter les signaux IQ au format int16 ou
float32 little-endian accompagne d'un descripteur JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.signal import windows as sig_windows

from tcr_features import (
    VIDEO_N_BINS,
    log_frequency_grid,
    video_feature_from_iq,
)

# ---------------------------------------------------------------------------
# Constantes du modele de signal
# ---------------------------------------------------------------------------
TM_SUBCARRIER_HZ = 65_536.0
MAJOR_TONE_HZ = 100_000.0
MINOR_TONE_HZ = 20_000.0
CARRIER_OFFSET_HZ = 50_000.0
FREQ_ERROR_FRAC = 0.10

# --- Configurations Intelsat / COMSAT -------------------------------------
# Le ton majeur vaut exactement 1 MHz / 36 et les tons mineurs en sont des
# sous-multiples : 1 MHz/(36*7) ~ 3968 Hz, /14 ~ 283.45 Hz, /8 ~ 35.4 Hz.
INTELSAT_MAJOR_HZ = 1_000_000.0 / 36.0
INTELSAT_MINOR_TONES_HZ = (
    INTELSAT_MAJOR_HZ / 7.0,
    INTELSAT_MAJOR_HZ / (7.0 * 14.0),
    INTELSAT_MAJOR_HZ / (7.0 * 14.0 * 8.0),
)
INTELSAT_MINOR_LABELS = ("3968", "283.45", "35.4")
INTELSAT_TM_RANGE_HZ = (50_000.0, 80_000.0)
INTELSAT_RATE_MIN_HZ = 500.0
# Marge entre le bord du lobe principal TM et le ton majeur de ranging.
INTELSAT_LOBE_GUARD_HZ = 1_000.0

STANDARDS = ("ESA", "Intelsat")
STANDARD_PROBS = (0.5, 0.5)
STANDARD_LABELS = {"ESA": "ESA/ECSS", "Intelsat": "Intelsat/COMSAT"}

TM_INDEX_RANGE = (0.5, 1.5)
MAJOR_INDEX_RANGE = (0.5, 1.0)
MINOR_INDEX_RANGE = (0.2, 0.6)
SNR_RANGE_DB = (5.0, 30.0)

# Codages possibles de la telemetrie. NRZ-L et NRZ-M forment la classe NRZ
# (le reseau detecte NRZ vs SP) ; SP-L est le split-phase / Manchester.
TM_ENCODINGS = ("NRZ-L", "NRZ-M", "SP-L")
TM_ENCODING_PROBS = (0.25, 0.25, 0.50)

DEFAULT_FS = 1_000_000.0
FS_RANGE_HZ = (500_000.0, 1_000_000.0)
DEFAULT_N_FFT = 2048
# Frequence de reference pour la correction de densite spectrale (voir
# corrected_psd_db) : le spectre injecte au reseau est ramene a ce Fs.
PSD_REF_FS_HZ = 1_000_000.0

CASES = (
    "carrier",
    "tm",
    "major",
    "tm+major",
    "tm+major+minor",
    "major+minor",
)
NOISE_CASE = "noise"

CASE_FLAGS: dict[str, tuple[bool, bool, bool]] = {
    # (tm, major, minor)
    "carrier": (False, False, False),
    "tm": (True, False, False),
    "major": (False, True, False),
    "tm+major": (True, True, False),
    "tm+major+minor": (True, True, True),
    "major+minor": (False, True, True),
    "noise": (False, False, False),
}

# Colonnes du fichier de labels (ordre stable, utilise par le CSV et le NPZ).
LABEL_KEYS: tuple[tuple[str, Any], ...] = (
    ("carrier_present", np.int8),
    ("carrier_offset_hz", np.float32),
    ("standard", np.str_),                   # ESA ou Intelsat
    ("tm_present", np.int8),
    ("tm_mod_index", np.float32),
    ("tm_subcarrier_hz", np.float32),        # frequence absolue en bande de base
    ("tm_subcarrier_rel_hz", np.float32),    # frequence relative a la porteuse
    ("tm_symbol_rate", np.float32),
    ("tm_encoding", np.str_),                # NRZ-L, NRZ-M, SP-L (vide si TM absente)
    ("tm_sp", np.int8),                      # 1 = SP-L (Manchester), 0 = NRZ, -1 = absent
    ("major_present", np.int8),
    ("major_mod_index", np.float32),
    ("major_freq_hz", np.float32),           # frequence absolue
    ("major_freq_rel_hz", np.float32),       # relative a la porteuse
    ("minor_present", np.int8),
    ("minor_mod_index", np.float32),
    ("minor_freq_hz", np.float32),           # frequence absolue
    ("minor_freq_rel_hz", np.float32),       # relative a la porteuse
    ("minor_tone_class", np.int8),           # 0/1/2 = 3968/283.45/35.4 Hz (Intelsat)
    ("snr_db", np.float32),
    ("n_avg", np.int32),
    ("fs_hz", np.float32),
    ("case", np.str_),
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class SimConfig:
    """Parametres de generation d'un jeu de donnees."""

    fs: float = DEFAULT_FS
    # Si fs_range est renseigne, chaque signal tire son Fs uniformement dans
    # cette plage (le champ fs sert alors de repli / valeur nominale).
    fs_range: tuple[float, float] | None = None
    n_fft: int = DEFAULT_N_FFT
    n_avg_choices: tuple[int, ...] = (16, 32, 64, 128, 256)
    n_avg_probs: tuple[float, ...] = (0.15, 0.25, 0.30, 0.20, 0.10)
    fixed_n_avg: int | None = None
    p_noise: float = 0.10
    symbol_rates: tuple[int, ...] = (32768, 16384, 8192, 4096, 2048)
    symbol_rate_probs: tuple[float, ...] = (0.28, 0.28, 0.22, 0.16, 0.06)
    tm_encodings: tuple[str, ...] = TM_ENCODINGS
    tm_encoding_probs: tuple[float, ...] = TM_ENCODING_PROBS
    tm_subcarrier_hz: float = TM_SUBCARRIER_HZ
    major_tone_hz: float = MAJOR_TONE_HZ
    minor_tone_hz: float = MINOR_TONE_HZ
    freq_error_frac: float = FREQ_ERROR_FRAC
    carrier_offset_hz: float = CARRIER_OFFSET_HZ
    tm_index_range: tuple[float, float] = TM_INDEX_RANGE
    major_index_range: tuple[float, float] = MAJOR_INDEX_RANGE
    minor_index_range: tuple[float, float] = MINOR_INDEX_RANGE
    snr_range_db: tuple[float, float] = SNR_RANGE_DB
    minor_submod_prob: float = 0.25
    minor_submod_freqs: tuple[float, ...] = (4000.0, 800.0, 160.0)
    minor_submod_index_range: tuple[float, float] = (0.05, 0.15)
    # --- Normes et specificites Intelsat / COMSAT --------------------------
    standards: tuple[str, ...] = STANDARDS
    standard_probs: tuple[float, ...] = STANDARD_PROBS
    intelsat_tm_range_hz: tuple[float, float] = INTELSAT_TM_RANGE_HZ
    intelsat_major_hz: float = INTELSAT_MAJOR_HZ
    intelsat_minor_tones_hz: tuple[float, ...] = INTELSAT_MINOR_TONES_HZ
    intelsat_minor_probs: tuple[float, ...] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    intelsat_rate_min_hz: float = INTELSAT_RATE_MIN_HZ
    intelsat_lobe_guard_hz: float = INTELSAT_LOBE_GUARD_HZ

    def n_avg_for(self, rng: np.random.Generator) -> int:
        if self.fixed_n_avg is not None:
            return int(self.fixed_n_avg)
        probs = np.asarray(self.n_avg_probs, dtype=float)
        probs = probs / probs.sum()
        return int(rng.choice(np.asarray(self.n_avg_choices), p=probs))

    def fs_for(self, rng: np.random.Generator) -> float:
        if self.fs_range is not None:
            lo, hi = self.fs_range
            return float(rng.uniform(float(lo), float(hi)))
        return float(self.fs)

    def nominal_fs(self) -> float:
        if self.fs_range is not None:
            lo, hi = self.fs_range
            return 0.5 * (float(lo) + float(hi))
        return float(self.fs)


# ---------------------------------------------------------------------------
# Generation des parametres
# ---------------------------------------------------------------------------
def intelsat_max_symbol_rate(
    f_tm_rel_hz: float,
    f_major_rel_hz: float,
    encoding: str,
    guard_hz: float = INTELSAT_LOBE_GUARD_HZ,
    rate_min_hz: float = INTELSAT_RATE_MIN_HZ,
) -> float:
    """Debit symbole maximal Intelsat sans recouvrement du lobe et des tons.

    Le lobe principal de la modulation de donnees autour de la sous-porteuse
    TM s'etend environ sur +/- Rs en NRZ (NRZ-L/NRZ-M) et +/- 2*Rs en SP-L
    (Manchester). Pour qu'il ne recouvre pas le ton majeur (27.777 kHz), on
    impose ``f_tm - facteur*Rs > f_maj + garde`` ; on conserve aussi la borne
    constructeur ``Rs <= f_tm / 2``.
    """
    factor = 2.0 if encoding == "SP-L" else 1.0
    available = float(f_tm_rel_hz) - float(f_major_rel_hz) - float(guard_hz)
    by_tone = available / factor
    by_subcarrier = float(f_tm_rel_hz) / 2.0
    return float(max(rate_min_hz, min(by_subcarrier, by_tone)))


def sample_params(
    rng: np.random.Generator,
    cfg: SimConfig,
    force_case: str | None = None,
    force_standard: str | None = None,
    force_minor_tone_class: int | None = None,
) -> dict[str, Any]:
    """Tire aleatoirement une norme, un cas de signal et tous ses parametres."""
    if force_standard is None:
        stds = np.asarray(cfg.standards)
        std_probs = np.asarray(cfg.standard_probs, dtype=float)
        if std_probs.size != stds.size:
            std_probs = np.ones(stds.size, dtype=float)
        std_probs = std_probs / std_probs.sum()
        standard = str(rng.choice(stds, p=std_probs))
    else:
        standard = str(force_standard)
        if standard not in STANDARDS:
            raise ValueError(f"Norme inconnue : {standard}")

    if force_case is None:
        is_noise = bool(rng.random() < cfg.p_noise)
        case = NOISE_CASE if is_noise else str(rng.choice(np.asarray(CASES)))
    else:
        case = str(force_case)
        is_noise = case == NOISE_CASE

    tm_p, maj_p, min_p = CASE_FLAGS[case]

    f_off = float(rng.uniform(-cfg.carrier_offset_hz, cfg.carrier_offset_hz))
    m_tm = float(rng.uniform(*cfg.tm_index_range))
    m_maj = float(rng.uniform(*cfg.major_index_range))
    m_min = float(rng.uniform(*cfg.minor_index_range))
    snr_db = float(rng.uniform(*cfg.snr_range_db))

    # Codage de la TM (NRZ-L / NRZ-M / SP-L), tire uniquement si la TM existe.
    if tm_p:
        encodings = np.asarray(cfg.tm_encodings)
        enc_probs = np.asarray(cfg.tm_encoding_probs, dtype=float)
        enc_probs = enc_probs / enc_probs.sum()
        tm_encoding: str | None = str(rng.choice(encodings, p=enc_probs))
        tm_sp = 1 if tm_encoding == "SP-L" else 0
    else:
        tm_encoding = None
        tm_sp = -1

    minor_tone_class = -1
    if standard == "Intelsat":
        lo, hi = cfg.intelsat_tm_range_hz
        f_tm = float(rng.uniform(float(lo), float(hi)))
        f_maj = float(cfg.intelsat_major_hz)
        if min_p:
            tones = np.asarray(cfg.intelsat_minor_tones_hz, dtype=float)
            if force_minor_tone_class is not None and 0 <= int(force_minor_tone_class) < len(tones):
                minor_tone_class = int(force_minor_tone_class)
            else:
                probs = np.asarray(cfg.intelsat_minor_probs, dtype=float)
                probs = probs / probs.sum()
                minor_tone_class = int(rng.choice(np.arange(len(tones)), p=probs))
            f_min = float(tones[minor_tone_class])
        else:
            f_min = float(cfg.intelsat_minor_tones_hz[0])
        if tm_p:
            max_rate = intelsat_max_symbol_rate(
                f_tm,
                f_maj,
                tm_encoding or "NRZ-L",
                guard_hz=cfg.intelsat_lobe_guard_hz,
                rate_min_hz=cfg.intelsat_rate_min_hz,
            )
            rmin = float(cfg.intelsat_rate_min_hz)
            # Tirage log-uniforme pour couvrir 500 bauds a Rs_max.
            symbol_rate = float(
                math.exp(rng.uniform(math.log(rmin), math.log(max(max_rate, rmin * 1.001))))
            )
        else:
            symbol_rate = float(cfg.intelsat_rate_min_hz)
        # Pas de sous-modulation basse frequence additionnelle en Intelsat :
        # les tons mineurs sont deja des sous-harmoniques du ton majeur.
        submod = None
    else:
        f_tm = float(
            cfg.tm_subcarrier_hz
            * (1.0 + rng.uniform(-cfg.freq_error_frac, cfg.freq_error_frac))
        )
        f_maj = float(
            cfg.major_tone_hz
            * (1.0 + rng.uniform(-cfg.freq_error_frac, cfg.freq_error_frac))
        )
        f_min = float(
            cfg.minor_tone_hz
            * (1.0 + rng.uniform(-cfg.freq_error_frac, cfg.freq_error_frac))
        )
        symbol_rate = int(
            rng.choice(np.asarray(cfg.symbol_rates), p=np.asarray(cfg.symbol_rate_probs))
        )
        # Modulation basse frequence optionnelle du ton mineur (sous-harmoniques).
        submod = None
        if min_p and rng.random() < cfg.minor_submod_prob:
            submod = {
                "freq_hz": float(rng.choice(np.asarray(cfg.minor_submod_freqs))),
                "index_rad": float(rng.uniform(*cfg.minor_submod_index_range)),
                "phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
            }

    return {
        "case": case,
        "standard": standard,
        "carrier_present": not is_noise,
        "carrier_offset_hz": f_off,
        "carrier_phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
        "tm_present": tm_p,
        "tm_mod_index": m_tm,
        "tm_subcarrier_rel_hz": f_tm,
        "tm_subcarrier_hz": f_off + f_tm,
        "tm_phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
        "tm_symbol_rate": symbol_rate,
        "tm_encoding": tm_encoding,
        "tm_sp": tm_sp,
        "major_present": maj_p,
        "major_mod_index": m_maj,
        "major_freq_rel_hz": f_maj,
        "major_freq_hz": f_off + f_maj,
        "major_phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
        "minor_present": min_p,
        "minor_mod_index": m_min,
        "minor_freq_rel_hz": f_min,
        "minor_freq_hz": f_off + f_min,
        "minor_phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
        "minor_tone_class": minor_tone_class,
        "minor_submod": submod,
        "snr_db": snr_db,
    }


# ---------------------------------------------------------------------------
# Synthese du signal
# ---------------------------------------------------------------------------
def synthesize(
    params: dict[str, Any],
    cfg: SimConfig,
    n_samples: int,
    rng: np.random.Generator,
    fs: float | None = None,
) -> np.ndarray:
    """Genere le signal IQ complexe (puissance signal = 1, bruit ajoute)."""
    fs = float(fs if fs is not None else cfg.fs)
    t = np.arange(n_samples, dtype=np.float64) / fs

    if params["carrier_present"]:
        phase = 2.0 * math.pi * params["carrier_offset_hz"] * t + params["carrier_phase_rad"]

        if params["tm_present"]:
            rs = float(params["tm_symbol_rate"])
            n_bits = int(math.ceil(n_samples * rs / fs)) + 4
            bits = rng.integers(0, 2, size=n_bits).astype(np.float64) * 2.0 - 1.0
            sym_idx = np.floor(t * rs).astype(np.int64)
            np.clip(sym_idx, 0, n_bits - 1, out=sym_idx)
            encoding = params.get("tm_encoding") or "NRZ-L"
            if encoding == "NRZ-L":
                data = bits[sym_idx]
            elif encoding == "NRZ-M":
                # NRZ-M : un bit 1 provoque une transition de niveau, un bit 0
                # conserve le niveau precedent (niveau initial aleatoire).
                marks = (bits > 0).astype(np.int64)
                state0 = 1.0 if int(rng.integers(0, 2)) == 1 else -1.0
                levels = state0 * np.where((np.cumsum(marks) % 2) == 0, 1.0, -1.0)
                data = levels[sym_idx]
            elif encoding == "SP-L":
                # SP-L (split-phase / Manchester) : transition au milieu de
                # chaque bit (premiere demi-periode = bit, seconde = -bit).
                half = np.where(((t * rs) % 1.0) < 0.5, 1.0, -1.0)
                data = bits[sym_idx] * half
            else:
                raise ValueError(f"Codage TM inconnu : {encoding}")
            phase += (
                params["tm_mod_index"]
                * data
                * np.cos(2.0 * math.pi * params["tm_subcarrier_rel_hz"] * t + params["tm_phase_rad"])
            )

        if params["major_present"]:
            phase += params["major_mod_index"] * np.cos(
                2.0 * math.pi * params["major_freq_rel_hz"] * t + params["major_phase_rad"]
            )

        if params["minor_present"]:
            minor_phase = 2.0 * math.pi * params["minor_freq_rel_hz"] * t + params["minor_phase_rad"]
            submod = params.get("minor_submod")
            if submod is not None:
                square = np.sign(
                    np.sin(2.0 * math.pi * submod["freq_hz"] * t + submod["phase_rad"])
                )
                minor_phase = minor_phase + submod["index_rad"] * square
            phase += params["minor_mod_index"] * np.cos(minor_phase)

        iq = np.exp(1j * phase)
        noise_power = 10.0 ** (-params["snr_db"] / 10.0)
    else:
        iq = np.zeros(n_samples, dtype=np.complex128)
        noise_power = 1.0

    sigma = math.sqrt(noise_power / 2.0)
    iq = iq + sigma * (
        rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)
    )
    return iq.astype(np.complex64)


# ---------------------------------------------------------------------------
# Spectre moyenne
# ---------------------------------------------------------------------------
def averaged_spectrum(
    iq: np.ndarray,
    fs: float,
    n_fft: int = DEFAULT_N_FFT,
    n_avg: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Spectre de puissance moyenne en dB/Hz et axe des frequences.

    Le signal est d'abord normalise en puissance totale (RMS = 1) afin que le
    niveau absolu du spectre reste comparable d'une acquisition a l'autre.
    """
    iq = np.asarray(iq, dtype=np.complex128)
    n_avail = len(iq) // n_fft
    if n_avail < 1:
        raise ValueError(f"Signal trop court : {len(iq)} < n_fft={n_fft}")
    if n_avg is None:
        n_avg = n_avail
    n_avg = max(1, min(int(n_avg), n_avail))

    used = iq[: n_avg * n_fft]
    rms = math.sqrt(float(np.mean(np.abs(used) ** 2)))
    if rms > 0:
        used = used / rms

    win = sig_windows.hann(n_fft, sym=False)
    seg = used.reshape(n_avg, n_fft) * win[None, :]
    spec = np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)
    psd = np.mean(np.abs(spec) ** 2, axis=0) / (fs * float(np.sum(win**2)))
    psd_db = 10.0 * np.log10(psd + 1e-30)

    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs))
    return psd_db.astype(np.float32), freqs.astype(np.float64)


def corrected_psd_db(
    spectrum_db: np.ndarray, fs: float, ref_fs: float = PSD_REF_FS_HZ
) -> np.ndarray:
    """Ramene une densite spectrale en dB/Hz a la reference Fs=1 MHz.

    La densite spectrale brute est divisee par Fs (dB/Hz) : pour un meme SNR
    relatif a la bande de numerisation, le plancher de bruit depend donc de Fs.
    On ajoute 10*log10(Fs/1 MHz) pour que les entrees du reseau (plancher de
    bruit, hauteur des raies) ne dependent plus que du SNR et des formes
    spectrales, et non du Fs choisi. Pour Fs=1 MHz la correction est nulle.
    """
    fs_arr = np.asarray(fs, dtype=np.float64)
    offset = 10.0 * np.log10(np.maximum(fs_arr, 1e-9) / float(ref_fs))
    arr = np.asarray(spectrum_db, dtype=np.float32)
    while offset.ndim < arr.ndim:
        offset = offset[..., None]
    return (arr + offset.astype(np.float32)).astype(np.float32)


# ---------------------------------------------------------------------------
# Fabrication d'un echantillon
# ---------------------------------------------------------------------------
def make_sample(
    rng: np.random.Generator,
    cfg: SimConfig,
    force_case: str | None = None,
    force_standard: str | None = None,
    return_video: bool = False,
    force_minor_tone_class: int | None = None,
) -> tuple[Any, ...]:
    """Retourne (spectre_db, labels, iq_brut[, video_db])."""
    params = sample_params(
        rng,
        cfg,
        force_case=force_case,
        force_standard=force_standard,
        force_minor_tone_class=force_minor_tone_class,
    )
    n_avg = cfg.n_avg_for(rng)
    fs = cfg.fs_for(rng)
    n_samples = n_avg * cfg.n_fft
    iq = synthesize(params, cfg, n_samples, rng, fs=fs)
    spectrum, _ = averaged_spectrum(iq, fs, cfg.n_fft, n_avg)

    labels: dict[str, Any] = {
        "case": params["case"],
        "standard": str(params.get("standard", "ESA")),
        "n_avg": n_avg,
        "fs_hz": float(fs),
        "carrier_present": int(params["carrier_present"]),
        "carrier_offset_hz": float(params["carrier_offset_hz"]) if params["carrier_present"] else math.nan,
        "snr_db": float(params["snr_db"]) if params["carrier_present"] else math.nan,
        "tm_present": int(params["tm_present"]),
        "major_present": int(params["major_present"]),
        "minor_present": int(params["minor_present"]),
    }
    for comp in ("tm", "major", "minor"):
        present = bool(params[f"{comp}_present"])
        if comp == "tm":
            labels["tm_mod_index"] = float(params["tm_mod_index"]) if present else math.nan
            labels["tm_subcarrier_hz"] = float(params["tm_subcarrier_hz"]) if present else math.nan
            labels["tm_subcarrier_rel_hz"] = float(params["tm_subcarrier_rel_hz"]) if present else math.nan
            labels["tm_symbol_rate"] = float(params["tm_symbol_rate"]) if present else -1.0
            labels["tm_encoding"] = str(params["tm_encoding"] or "")
            labels["tm_sp"] = int(params["tm_sp"]) if present else -1
        else:
            labels[f"{comp}_mod_index"] = float(params[f"{comp}_mod_index"]) if present else math.nan
            labels[f"{comp}_freq_hz"] = float(params[f"{comp}_freq_hz"]) if present else math.nan
            labels[f"{comp}_freq_rel_hz"] = float(params[f"{comp}_freq_rel_hz"]) if present else math.nan
            if comp == "minor":
                labels["minor_tone_class"] = (
                    int(params.get("minor_tone_class", -1)) if present else -1
                )

    if not return_video:
        return spectrum, labels, iq
    video_db = video_feature_from_iq(
        iq,
        fs,
        params["carrier_offset_hz"],
        params["carrier_phase_rad"],
    )
    return spectrum, labels, iq, video_db


# ---------------------------------------------------------------------------
# Ecriture / lecture IQ + descripteur JSON
# ---------------------------------------------------------------------------
def write_iq(
    iq: np.ndarray,
    path_stem: str | Path,
    fs: float,
    center_freq_hz: float = 0.0,
    dtype: str = "int16",
    extra: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Ecrit le fichier IQ (I,Q entrelaces, little endian) et son JSON."""
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    iq = np.asarray(iq, dtype=np.complex64)
    n = len(iq)

    if dtype == "int16":
        # Echelle adaptee pour utiliser toute la dynamique sans ecretage.
        peak = float(max(np.max(np.abs(iq.real)), np.max(np.abs(iq.imag)), 1e-12))
        scale = 32000.0 / peak
        raw = np.empty(2 * n, dtype="<i2")
        raw[0::2] = np.clip(np.round(iq.real * scale), -32768, 32767).astype("<i2")
        raw[1::2] = np.clip(np.round(iq.imag * scale), -32768, 32767).astype("<i2")
    elif dtype == "float32":
        scale = 1.0
        raw = np.empty(2 * n, dtype="<f4")
        raw[0::2] = iq.real
        raw[1::2] = iq.imag
    else:
        raise ValueError("dtype doit etre 'int16' ou 'float32'")

    iq_path = stem.with_suffix(".iq")
    raw.tofile(iq_path)

    desc: dict[str, Any] = {
        "center_freq_hz": float(center_freq_hz),
        "sample_rate_hz": float(fs),
        "fs_hz": float(fs),
        "n_samples": int(n),
        "dtype": dtype,
        "format": "complex_interleaved_little_endian",
        "file": iq_path.name,
        "int16_scale": float(scale),
    }
    if extra:
        desc.update(extra)
    json_path = stem.with_suffix(".json")
    json_path.write_text(json.dumps(desc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return iq_path, json_path


def read_iq(descriptor: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Lit un fichier IQ decrit par un JSON.

    Le descripteur doit contenir au minimum sample_rate_hz (ou fs_hz/fs) et
    n_samples, et le nom du fichier binaire (cle 'file') ou un fichier de meme
    radical. Les complexes sont renvoyes en complex64, normalises en int16.
    """
    desc_path = Path(descriptor)
    desc = json.loads(desc_path.read_text(encoding="utf-8"))
    if "file" in desc:
        iq_path = desc_path.parent / desc["file"]
    else:
        candidates = [desc_path.with_suffix(s) for s in (".iq", ".bin", ".raw", ".dat")]
        iq_path = next((p for p in candidates if p.exists()), candidates[0])
    if not iq_path.exists():
        raise FileNotFoundError(f"Fichier IQ introuvable : {iq_path}")

    dtype = str(desc.get("dtype", "int16")).lower()
    n = int(desc.get("n_samples", 0))
    if dtype.startswith("int16"):
        raw = np.fromfile(iq_path, dtype="<i2")
        raw = raw[: 2 * n] if n > 0 else raw
        iq = raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)
        iq /= float(desc.get("int16_scale", 32768.0))
    elif dtype.startswith("float32"):
        raw = np.fromfile(iq_path, dtype="<f4")
        raw = raw[: 2 * n] if n > 0 else raw
        iq = raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)
    else:
        raise ValueError(f"dtype non supporte : {dtype}")

    if n > 0 and len(iq) != n:
        raise ValueError(f"Taille IQ incoherente : {len(iq)} != {n}")
    return iq.astype(np.complex64), desc


# ---------------------------------------------------------------------------
# Jeux de donnees
# ---------------------------------------------------------------------------
def generate_dataset(
    n_samples: int,
    cfg: SimConfig,
    seed: int,
    export_iq_dir: str | Path | None = None,
    iq_dtype: str = "int16",
    verbose: bool = True,
    stratified: bool = False,
) -> dict[str, Any]:
    """Genere n_samples spectres + labels (+ fichiers IQ optionnels)."""
    rng = np.random.default_rng(seed)
    spectra = np.empty((n_samples, cfg.n_fft), dtype=np.float32)
    video_spectra = np.empty((n_samples, VIDEO_N_BINS), dtype=np.float32)
    video_freqs = log_frequency_grid(VIDEO_N_BINS)
    label_arrays: dict[str, np.ndarray] = {}
    for key, dtype in LABEL_KEYS:
        if key == "case":
            label_arrays[key] = np.empty(n_samples, dtype="<U16")
        elif key == "tm_encoding":
            label_arrays[key] = np.empty(n_samples, dtype="<U8")
        elif key == "standard":
            label_arrays[key] = np.empty(n_samples, dtype="<U16")
        else:
            label_arrays[key] = np.empty(n_samples, dtype=dtype)

    cases_list: list[str | None]
    standards_list: list[str | None]
    minor_class_list: list[int | None]
    if stratified:
        n_noise = int(round(cfg.p_noise * n_samples))
        n_noise = min(max(n_noise, 0), n_samples)
        cases_list = [NOISE_CASE] * n_noise
        remaining = n_samples - n_noise
        for k, case in enumerate(CASES):
            count = remaining // len(CASES) + (1 if k < remaining % len(CASES) else 0)
            cases_list.extend([case] * count)
        rng.shuffle(cases_list)
        standards_list = [None] * n_samples
        std_cycle: list[str] = []
        stds = list(cfg.standards)
        if stds:
            for j in range(remaining):
                std_cycle.append(stds[j % len(stds)])
            rng.shuffle(std_cycle)
            idx_std = 0
            for i, case in enumerate(cases_list):
                if case != NOISE_CASE and idx_std < len(std_cycle):
                    standards_list[i] = std_cycle[idx_std]
                    idx_std += 1
        # Equilibre les 3 classes de ton mineur Intelsat dans le jeu stratifie.
        minor_class_list = [None] * n_samples
        mt_indices = [
            i
            for i in range(n_samples)
            if cases_list[i] not in (None, NOISE_CASE)
            and standards_list[i] == "Intelsat"
            and CASE_FLAGS[str(cases_list[i])][2]
        ]
        if mt_indices and cfg.intelsat_minor_tones_hz:
            n_tones = len(cfg.intelsat_minor_tones_hz)
            cycle = [j % n_tones for j in range(len(mt_indices))]
            rng.shuffle(cycle)
            for i, cls in zip(mt_indices, cycle):
                minor_class_list[i] = int(cls)
    else:
        cases_list = [None] * n_samples
        standards_list = [None] * n_samples
        minor_class_list = [None] * n_samples

    export_dir = Path(export_iq_dir) if export_iq_dir is not None else None
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n_samples):
        spectrum, labels, iq, video_db = make_sample(
            rng,
            cfg,
            force_case=cases_list[i],
            force_standard=standards_list[i],
            return_video=True,
            force_minor_tone_class=minor_class_list[i],
        )
        spectra[i] = spectrum
        video_spectra[i] = video_db
        for key, _ in LABEL_KEYS:
            label_arrays[key][i] = labels[key]

        if export_dir is not None:
            n_avg = int(labels["n_avg"])
            fs = float(labels["fs_hz"])
            stem = export_dir / f"sample_{i:04d}"
            write_iq(
                iq,
                stem,
                fs=fs,
                dtype=iq_dtype,
                extra={"n_fft": cfg.n_fft, "n_averages": n_avg},
            )
        if verbose and (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n_samples} signaux generes", flush=True)

    fs_nominal = cfg.nominal_fs()
    freqs = np.fft.fftshift(np.fft.fftfreq(cfg.n_fft, d=1.0 / fs_nominal)).astype(np.float64)
    fs_all = np.asarray(label_arrays["fs_hz"], dtype=np.float64)
    meta = {
        "fs_hz": float(fs_nominal),
        "fs_range_hz": (
            [float(cfg.fs_range[0]), float(cfg.fs_range[1])]
            if cfg.fs_range is not None
            else None
        ),
        "fs_min_hz": float(fs_all.min()) if n_samples else float(fs_nominal),
        "fs_max_hz": float(fs_all.max()) if n_samples else float(fs_nominal),
        "fs_variable": bool(cfg.fs_range is not None),
        "n_fft": cfg.n_fft,
        "seed": seed,
        "n_samples": n_samples,
        "config": asdict(cfg),
        "freqs_hz": freqs.tolist(),
        "video_n_bins": VIDEO_N_BINS,
        "video_freqs_hz": video_freqs.tolist(),
    }
    return {
        "spectra": spectra,
        "video_spectra": video_spectra,
        "labels": label_arrays,
        "freqs_hz": freqs,
        "video_freqs_hz": video_freqs,
        "meta": meta,
    }


def save_dataset(dataset: dict[str, Any], out_dir: str | Path) -> Path:
    """Sauvegarde spectra.npz, labels.csv et meta.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "spectra": dataset["spectra"],
        "freqs_hz": dataset["freqs_hz"],
    }
    if "video_spectra" in dataset:
        arrays["video_spectra"] = dataset["video_spectra"]
        arrays["video_freqs_hz"] = np.asarray(
            dataset.get("video_freqs_hz", log_frequency_grid(VIDEO_N_BINS)),
            dtype=np.float64,
        )
    arrays.update(dataset["labels"])
    np.savez_compressed(out / "spectra.npz", **arrays)

    keys = [k for k, _ in LABEL_KEYS]
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(keys)
        for i in range(len(dataset["spectra"])):
            row = []
            for key in keys:
                value = dataset["labels"][key][i]
                if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
                    row.append("")
                else:
                    row.append(str(value))
            writer.writerow(row)

    (out / "meta.json").write_text(
        json.dumps(dataset["meta"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def load_dataset(data_dir: str | Path) -> dict[str, Any]:
    """Charge un jeu de donnees produit par save_dataset."""
    data = Path(data_dir)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    with np.load(data / "spectra.npz", allow_pickle=False) as npz:
        arrays = {key: npz[key] for key in npz.files}
    spectra = arrays.pop("spectra")
    freqs = arrays.pop("freqs_hz")
    video_spectra = arrays.pop("video_spectra", None)
    video_freqs = arrays.pop("video_freqs_hz", None)
    if "fs_hz" not in arrays:
        # Anciens jeux de donnees : un seul Fs dans meta.json.
        fs_default = float(meta.get("fs_hz", DEFAULT_FS))
        arrays["fs_hz"] = np.full(len(spectra), fs_default, dtype=np.float32)
    if "standard" not in arrays:
        arrays["standard"] = np.full(len(spectra), "ESA", dtype="<U16")
    if "minor_tone_class" not in arrays:
        arrays["minor_tone_class"] = np.full(len(spectra), -1, dtype=np.int8)
    return {
        "spectra": spectra,
        "video_spectra": video_spectra,
        "labels": arrays,
        "freqs_hz": freqs,
        "video_freqs_hz": video_freqs,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generateur de signaux TCR simules (etape 1)")
    p.add_argument("--out", type=Path, default=Path("data"), help="repertoire de sortie")
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--test-seed", type=int, default=2027)
    p.add_argument(
        "--fs",
        type=float,
        default=None,
        help=f"Fs fixe en Hz (defaut : Fs variable dans [fs-min, fs-max], ex. {DEFAULT_FS:.0f})",
    )
    p.add_argument(
        "--fs-min",
        type=float,
        default=FS_RANGE_HZ[0],
        help="Fs minimal tire par signal (Hz)",
    )
    p.add_argument(
        "--fs-max",
        type=float,
        default=FS_RANGE_HZ[1],
        help="Fs maximal tire par signal (Hz)",
    )
    p.add_argument(
        "--fixed-fs",
        action="store_true",
        help="utilise un Fs fixe (--fs, defaut 1 MHz) au lieu de la plage fs-min/fs-max",
    )
    p.add_argument("--n-fft", type=int, default=DEFAULT_N_FFT)
    p.add_argument(
        "--n-avg",
        type=int,
        default=None,
        help="nombre fixe de salves moyennees (par defaut : aleatoire 16..256)",
    )
    p.add_argument("--p-noise", type=float, default=0.10, help="proportion de signaux sans porteuse")
    p.add_argument(
        "--standard",
        choices=("mixed", "ESA", "Intelsat"),
        default="mixed",
        help="norme des signaux : melange ESA/ECSS et Intelsat/COMSAT (defaut), ou une seule",
    )
    p.add_argument("--no-minor-submod", action="store_true", help="desactive la sous-modulation du ton mineur")
    p.add_argument("--export-test-iq", action="store_true", help="exporte les IQ du jeu de test")
    p.add_argument("--iq-dtype", choices=("int16", "float32"), default="int16")
    p.add_argument(
        "--no-stratified-test",
        action="store_true",
        help="desactive la stratification du jeu de test par type de signal",
    )
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-test", action="store_true")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    fixed_fs = args.fixed_fs or args.fs is not None
    if fixed_fs:
        fs_value = float(args.fs if args.fs is not None else DEFAULT_FS)
        fs_range = None
    else:
        fs_value = DEFAULT_FS
        fs_range = (float(args.fs_min), float(args.fs_max))
        if fs_range[0] <= 0 or fs_range[1] <= fs_range[0]:
            raise SystemExit(
                f"Plage Fs invalide : [{fs_range[0]:.0f}, {fs_range[1]:.0f}] Hz"
            )
    standards = STANDARDS if args.standard == "mixed" else (str(args.standard),)
    cfg = SimConfig(
        fs=fs_value,
        fs_range=fs_range,
        n_fft=args.n_fft,
        fixed_n_avg=args.n_avg,
        p_noise=args.p_noise,
        minor_submod_prob=0.0 if args.no_minor_submod else 0.25,
        standards=standards,
    )
    out = Path(args.out)
    if fixed_fs:
        print(f"Fs fixe : {fs_value:.0f} Hz")
    else:
        print(f"Fs variable par signal : {fs_range[0]:.0f} - {fs_range[1]:.0f} Hz")

    if not args.skip_train:
        print(f"Generation du jeu d'entrainement ({args.n_train} signaux)...")
        train = generate_dataset(args.n_train, cfg, seed=args.seed)
        save_dataset(train, out / "train")
        print(f"  -> {out / 'train'}")

    if not args.skip_test:
        print(f"Generation du jeu de test ({args.n_test} signaux)...")
        iq_dir = out / "test" / "iq" if args.export_test_iq else None
        test = generate_dataset(
            args.n_test,
            cfg,
            seed=args.test_seed,
            export_iq_dir=iq_dir,
            iq_dtype=args.iq_dtype,
            stratified=not args.no_stratified_test,
        )
        save_dataset(test, out / "test")
        print(f"  -> {out / 'test'}")
        if iq_dir is not None:
            print(f"  -> {iq_dir} ({args.n_test} fichiers IQ + JSON)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

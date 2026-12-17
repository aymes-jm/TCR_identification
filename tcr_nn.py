#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reseau de neurones detecteur/estimateur TCR.

Entree  : spectre de puissance moyenne (n_fft points) + rampe frequentielle.
Sorties : 4 probabilites de presence (porteuse, TM, ton majeur, ton mineur),
          4 frequences absolues (kHz, via cartes de chaleur + soft-argmax),
          3 indices de modulation, le debit symbole TM (classes), le type de
          codage TM (NRZ ou SP/Manchester) et le SNR.

Le modele est un CNN 1D dilate a resolution complete pour localiser precisement
les raies, combine a une branche globale (convolutions strides + pooling) pour
les decisions de presence et l'estimation des indices / du SNR.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from tcr_sim import (
    load_dataset,
    corrected_psd_db,
    DEFAULT_FS,
    DEFAULT_N_FFT,
    TM_INDEX_RANGE,
    MAJOR_INDEX_RANGE,
    MINOR_INDEX_RANGE,
    SNR_RANGE_DB,
    STANDARDS,
    INTELSAT_MINOR_TONES_HZ,
    INTELSAT_MINOR_LABELS,
)
from tcr_features import VIDEO_N_BINS, log_frequency_grid

# Ordre des composantes : porteuse, TM, ton majeur, ton mineur.
COMPONENTS = ("carrier", "tm", "major", "minor")
INDEX_RANGES = (TM_INDEX_RANGE, MAJOR_INDEX_RANGE, MINOR_INDEX_RANGE)
INDEX_NAMES = ("tm", "major", "minor")

N_PRESENCE = 4
N_FREQ = 4
N_INDEX = 3
N_STANDARDS = len(STANDARDS)
N_MINOR_TONES = len(INTELSAT_MINOR_TONES_HZ)

# Plage du debit symbole continu (Intelsat : 500 bauds a f_tm/2 <= 40 kbauds).
SYMBOL_RATE_MIN_HZ = 500.0
SYMBOL_RATE_MAX_HZ = 40_000.0
LOG_RATE_MIN = math.log(SYMBOL_RATE_MIN_HZ)
LOG_RATE_MAX = math.log(SYMBOL_RATE_MAX_HZ)
RATE_REL_TOLERANCE = 0.10
DEFAULT_ESA_SYMBOL_RATES = (32768, 16384, 8192, 4096, 2048)


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def masked_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred, target, beta=beta, reduction="none")
    mask = mask.to(loss.dtype)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def gaussian_heatmap_target(
    freq_norm: torch.Tensor,
    n_bins: int,
    sigma_bins: float = 2.0,
) -> torch.Tensor:
    """Cibles gaussiennes [B, N] ou [B, C, N] a partir de frequences normalisees."""
    bins = torch.arange(n_bins, device=freq_norm.device, dtype=freq_norm.dtype)
    center = (freq_norm + 1.0) * 0.5 * n_bins
    if freq_norm.dim() == 1:
        target = torch.exp(-0.5 * ((bins[None, :] - center[:, None]) / sigma_bins) ** 2)
    else:
        target = torch.exp(
            -0.5 * ((bins[None, None, :] - center[..., None]) / sigma_bins) ** 2
        )
    return target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class TCRSpectrumDataset(Dataset):
    """Spectres RF + video + cibles normalisees pour l'entrainement/evaluation."""

    def __init__(
        self,
        dataset: dict[str, Any],
        indices: np.ndarray | None = None,
        norm: dict[str, float] | None = None,
        fs: float | None = None,
        n_fft: int | None = None,
        augment: bool = False,
        symbol_rates: tuple[int, ...] | None = None,
        n_video_bins: int | None = None,
    ) -> None:
        spectra = np.asarray(dataset["spectra"], dtype=np.float32)
        labels = dataset["labels"]
        meta = dataset.get("meta", {})
        fixed_fs = float(fs if fs is not None else meta.get("fs_hz", DEFAULT_FS))
        if "fs_hz" in labels:
            fs_all = np.asarray(labels["fs_hz"], dtype=np.float64)
        else:
            fs_all = np.full(len(spectra), fixed_fs, dtype=np.float64)
        self.n_fft = int(n_fft if n_fft is not None else spectra.shape[1])
        if symbol_rates is None:
            symbol_rates = tuple(
                meta.get("config", {}).get("symbol_rates", DEFAULT_ESA_SYMBOL_RATES)
            )
        self.symbol_rates = tuple(int(r) for r in symbol_rates)
        if indices is None:
            indices = np.arange(len(spectra), dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self.fs_values = fs_all[self.indices].astype(np.float64)
        self.fs = float(np.mean(self.fs_values)) if len(self.fs_values) else fixed_fs

        # Spectre RF ramene a la reference Fs=1 MHz.
        raw = spectra[self.indices]
        fs_sel = self.fs_values.astype(np.float32)
        corr = np.empty_like(raw, dtype=np.float32)
        for start in range(0, len(raw), 512):
            stop = min(len(raw), start + 512)
            corr[start:stop] = corrected_psd_db(raw[start:stop], fs_sel[start:stop, None])

        # Spectre video (phase demodulee) sur grille log.
        video_raw_all = dataset.get("video_spectra")
        if video_raw_all is None:
            n_video_bins = int(n_video_bins or VIDEO_N_BINS)
            self.video_freqs = np.asarray(
                dataset.get("video_freqs_hz", log_frequency_grid(n_video_bins)),
                dtype=np.float64,
            )
            video_valid = False
        else:
            video_raw_all = np.asarray(video_raw_all, dtype=np.float32)
            n_video_bins = int(n_video_bins or video_raw_all.shape[1])
            self.video_freqs = np.asarray(
                dataset.get("video_freqs_hz", log_frequency_grid(n_video_bins)),
                dtype=np.float64,
            )
            video_valid = True
        self.n_video_bins = int(n_video_bins)
        if video_valid:
            raw_video = video_raw_all[self.indices]
            corr_video = np.empty_like(raw_video, dtype=np.float32)
            for start in range(0, len(raw_video), 512):
                stop = min(len(raw_video), start + 512)
                corr_video[start:stop] = corrected_psd_db(
                    raw_video[start:stop], fs_sel[start:stop, None]
                )
        else:
            corr_video = np.zeros((len(self.indices), self.n_video_bins), dtype=np.float32)

        if norm is None:
            norm = {
                "mean": float(np.mean(corr)),
                "std": float(np.std(corr) + 1e-6),
                "video_mean": float(np.mean(corr_video)),
                "video_std": float(np.std(corr_video) + 1e-6),
            }
        else:
            norm = dict(norm)
        self.norm = norm
        self.has_video_norm = (
            video_valid
            and "video_mean" in norm
            and "video_std" in norm
            and float(norm.get("video_std", 0.0)) > 0
        )

        x = (corr - norm["mean"]) / norm["std"]
        x = np.clip(x, -8.0, 8.0).astype(np.float32)
        self.x = torch.from_numpy(x)
        self.ramp = torch.linspace(-1.0, 1.0 - 2.0 / self.n_fft, self.n_fft)

        if self.has_video_norm:
            xv = (corr_video - norm["video_mean"]) / norm["video_std"]
            xv = np.clip(xv, -8.0, 8.0).astype(np.float32)
            self.video_x = torch.from_numpy(xv)
        else:
            self.video_x = torch.zeros(
                (len(self.indices), self.n_video_bins), dtype=torch.float32
            )

        # Cibles -----------------------------------------------------------------
        def col(key: str) -> np.ndarray:
            return np.asarray(labels[key])[self.indices]

        carrier = col("carrier_present").astype(np.float32)
        tm = col("tm_present").astype(np.float32)
        major = col("major_present").astype(np.float32)
        minor = col("minor_present").astype(np.float32)
        presence = np.stack([carrier, tm, major, minor], axis=1)

        def freq_col(key: str) -> np.ndarray:
            v = col(key).astype(np.float64)
            v = np.nan_to_num(v, nan=0.0)
            return (v / (self.fs_values / 2.0)).astype(np.float32)

        freq = np.stack(
            [
                freq_col("carrier_offset_hz"),
                freq_col("tm_subcarrier_hz"),
                freq_col("major_freq_hz"),
                freq_col("minor_freq_hz"),
            ],
            axis=1,
        )
        freq_mask = presence.copy()

        def idx_col(key: str) -> np.ndarray:
            v = col(key).astype(np.float64)
            return np.nan_to_num(v, nan=0.0).astype(np.float32)

        idx_raw = np.stack(
            [idx_col("tm_mod_index"), idx_col("major_mod_index"), idx_col("minor_mod_index")],
            axis=1,
        )
        idx_norm = np.empty_like(idx_raw)
        for j, (lo, hi) in enumerate(INDEX_RANGES):
            idx_norm[:, j] = (idx_raw[:, j] - lo) / (hi - lo)
        idx_norm = np.clip(idx_norm, 0.0, 1.0)
        idx_mask = np.stack([tm, major, minor], axis=1)

        snr = col("snr_db").astype(np.float64)
        snr_nan = np.isnan(snr)
        snr = np.nan_to_num(snr, nan=SNR_RANGE_DB[0])
        snr_norm = (snr - SNR_RANGE_DB[0]) / (SNR_RANGE_DB[1] - SNR_RANGE_DB[0])
        snr_norm = np.clip(snr_norm, 0.0, 1.0).astype(np.float32)
        snr_mask = (~snr_nan).astype(np.float32)

        # Norme (ESA/ECSS vs Intelsat/COMSAT), evaluee si porteuse presente.
        if "standard" in labels:
            std_raw = col("standard").astype(str)
        else:
            std_raw = np.full(len(self.indices), "ESA", dtype="<U16")
        std_cls = np.array(
            [STANDARDS.index(v) if v in STANDARDS else 0 for v in std_raw],
            dtype=np.int64,
        )
        std_mask = (carrier > 0).astype(np.float32)
        is_esa = std_cls == STANDARDS.index("ESA")

        rate = col("tm_symbol_rate").astype(np.float64)
        rate_map = {r: i for i, r in enumerate(self.symbol_rates)}
        rate_cls = np.full(len(self.indices), -1, dtype=np.int64)
        for i, r in enumerate(rate):
            if tm[i] > 0 and is_esa[i] and math.isfinite(float(r)):
                ri = int(round(float(r)))
                if abs(float(r) - ri) < 1e-3 and ri in rate_map:
                    rate_cls[i] = rate_map[ri]
        rate_mask = is_esa & (tm > 0) & (rate_cls >= 0)

        # Debit continu : log-normalisation sur [500, 40000] bauds.
        rate_clamped = np.clip(rate, SYMBOL_RATE_MIN_HZ, SYMBOL_RATE_MAX_HZ)
        rate_log_norm = (np.log(rate_clamped) - LOG_RATE_MIN) / (LOG_RATE_MAX - LOG_RATE_MIN)
        rate_log_norm = np.where(tm > 0, np.clip(rate_log_norm, 0.0, 1.0), 0.0).astype(np.float32)
        rate_cont_mask = (tm > 0).astype(np.float32)

        # Ton mineur Intelsat : 0=3968, 1=283.45, 2=35.4 Hz.
        if "minor_tone_class" in labels:
            mt_raw = col("minor_tone_class").astype(np.int64)
        else:
            mt_raw = np.full(len(self.indices), -1, dtype=np.int64)
        intelsat = std_cls == STANDARDS.index("Intelsat")
        mt_valid = (
            (minor > 0)
            & intelsat
            & (mt_raw >= 0)
            & (mt_raw < N_MINOR_TONES)
        )
        mt_target = np.where(mt_valid, mt_raw, 0).astype(np.int64)
        mt_mask = mt_valid.astype(np.float32)

        # Codage TM : 1 = SP-L (Manchester), 0 = NRZ (L ou M), -1 = absent.
        if "tm_sp" in labels:
            enc_raw = col("tm_sp").astype(np.int64)
        else:
            enc_raw = np.full(len(self.indices), -1, dtype=np.int64)
        enc_valid = (tm > 0) & ((enc_raw == 0) | (enc_raw == 1))
        enc_target = (enc_raw == 1).astype(np.float32)
        enc_mask = enc_valid.astype(np.float32)

        self.targets = {
            "presence": torch.from_numpy(presence),
            "freq": torch.from_numpy(freq),
            "freq_mask": torch.from_numpy(freq_mask),
            "index": torch.from_numpy(idx_norm),
            "index_mask": torch.from_numpy(idx_mask),
            "snr": torch.from_numpy(snr_norm),
            "snr_mask": torch.from_numpy(snr_mask),
            "rate": torch.from_numpy(rate_cls),
            "rate_cont": torch.from_numpy(rate_log_norm),
            "rate_cont_mask": torch.from_numpy(rate_cont_mask),
            "rate_mask": torch.from_numpy(rate_mask.astype(np.float32)),
            "encoding": torch.from_numpy(enc_target),
            "encoding_mask": torch.from_numpy(enc_mask),
            "standard": torch.from_numpy(std_cls),
            "standard_mask": torch.from_numpy(std_mask),
            "minor_tone": torch.from_numpy(mt_target),
            "minor_tone_mask": torch.from_numpy(mt_mask),
            "video": self.video_x,
            "fs": torch.from_numpy(fs_sel.astype(np.float32)),
        }
        self.case = np.asarray(labels["case"])[self.indices]
        self.raw_labels = {k: np.asarray(v)[self.indices] for k, v in labels.items()}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = torch.stack([self.x[i], self.ramp], dim=0)
        return x, {k: v[i] for k, v in self.targets.items()}


# ---------------------------------------------------------------------------
# Modele
# ---------------------------------------------------------------------------
class TCRNet(nn.Module):
    def __init__(
        self,
        n_bins: int = DEFAULT_N_FFT,
        n_rates: int = 5,
        local_channels: int = 32,
        global_channels: int = 64,
        hidden: int = 128,
        dropout: float = 0.1,
        sigma_bins: float = 2.0,
        n_video_bins: int = VIDEO_N_BINS,
        use_video: bool = True,
        use_extended: bool = True,
    ) -> None:
        super().__init__()
        self.n_bins = int(n_bins)
        self.n_rates = int(n_rates)
        self.sigma_bins = float(sigma_bins)
        self.n_video_bins = int(n_video_bins)
        self.use_video = bool(use_video)
        self.use_extended = bool(use_extended)
        self.register_buffer("bin_norm", torch.linspace(-1.0, 1.0 - 2.0 / n_bins, n_bins))

        c = local_channels
        # Branche locale : resolution complete (pas de pooling), convolutions dilatees.
        self.local = nn.Sequential(
            nn.Conv1d(2, c, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=9, padding=4),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=7, padding=6, dilation=2),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=7, padding=12, dilation=4),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=5, padding=16, dilation=8),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=5, padding=32, dilation=16),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=3, padding=32, dilation=32),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=3, padding=64, dilation=64),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=3, padding=128, dilation=128),
            nn.GroupNorm(8, c),
            nn.GELU(),
        )
        self.n_local = n_bins // 2
        self.hm_head = nn.Conv1d(c, N_FREQ, kernel_size=1)
        self.hm_pos = nn.Parameter(torch.zeros(N_FREQ, n_bins))
        self.quantile_probs = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
        self.n_summary = 2 + len(self.quantile_probs)

        g = global_channels
        self.global_branch = nn.Sequential(
            nn.Conv1d(c, g, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, g),
            nn.GELU(),
            nn.Conv1d(g, g, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, g),
            nn.GELU(),
            nn.Conv1d(g, g, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, g),
            nn.GELU(),
            nn.Conv1d(g, g, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, g),
            nn.GELU(),
        )

        # Branche video : spectre log-frequence de la phase demodulee PM.
        video_embed = 0
        if self.use_video:
            self.video_branch = nn.Sequential(
                nn.Conv1d(1, 24, kernel_size=7, stride=2, padding=3),
                nn.GroupNorm(8, 24),
                nn.GELU(),
                nn.Conv1d(24, 40, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(8, 40),
                nn.GELU(),
                nn.Conv1d(40, 64, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            )
            self.video_summary_n = 2
            video_embed = 2 * 64 + self.video_summary_n

        self.fc = nn.Sequential(
            nn.Linear(2 * g + self.n_summary + video_embed, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.presence_head = nn.Linear(hidden, N_PRESENCE)
        self.index_head = nn.Linear(hidden, N_INDEX)
        self.snr_head = nn.Linear(hidden, 1)
        self.rate_head = nn.Linear(hidden, n_rates)
        self.encoding_head = nn.Linear(hidden, 1)
        if self.use_extended:
            self.standard_head = nn.Linear(hidden, N_STANDARDS)
            self.minor_tone_head = nn.Linear(hidden, N_MINOR_TONES)
            self.rate_cont_head = nn.Linear(hidden, 1)

    def _summary(self, x1d: torch.Tensor) -> torch.Tensor:
        mean = x1d.mean(dim=-1, keepdim=True)
        std = x1d.std(dim=-1, keepdim=True, unbiased=False)
        sorted_vals, _ = torch.sort(x1d, dim=-1)
        n = x1d.shape[-1]
        idx = torch.tensor(
            [int(round(p * (n - 1))) for p in self.quantile_probs],
            device=x1d.device,
            dtype=torch.long,
        )
        quantiles = sorted_vals[:, idx]
        return torch.cat([mean, std, quantiles], dim=1)

    def forward(
        self, x: torch.Tensor, video: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        h = self.local(x)
        hm = self.hm_head(h)
        if hm.shape[-1] != self.n_bins:
            hm = F.interpolate(hm, size=self.n_bins, mode="linear", align_corners=False)
        hm_logits = hm + self.hm_pos[None, :, :]

        g = self.global_branch(h)
        pooled = torch.cat(
            [F.adaptive_avg_pool1d(g, 1).flatten(1), F.adaptive_max_pool1d(g, 1).flatten(1)],
            dim=1,
        )
        with torch.no_grad():
            summary = self._summary(x[:, 0, :])
        feats: list[torch.Tensor] = [pooled, summary]
        if self.use_video:
            if video is None:
                video = torch.zeros(
                    (x.shape[0], self.n_video_bins),
                    device=x.device,
                    dtype=x.dtype,
                )
            v = self.video_branch(video.unsqueeze(1))
            vpool = torch.cat(
                [
                    F.adaptive_avg_pool1d(v, 1).flatten(1),
                    F.adaptive_max_pool1d(v, 1).flatten(1),
                ],
                dim=1,
            )
            with torch.no_grad():
                v_mean = video.mean(dim=-1, keepdim=True)
                v_std = video.std(dim=-1, keepdim=True, unbiased=False)
                vsum = torch.cat([v_mean, v_std], dim=1)
            feats.extend([vpool, vsum])
        z = self.fc(torch.cat(feats, dim=1))
        out = {
            "presence_logits": self.presence_head(z),
            "hm_logits": hm_logits,
            "index_logits": self.index_head(z),
            "snr_logit": self.snr_head(z).squeeze(-1),
            "rate_logits": self.rate_head(z),
            "encoding_logit": self.encoding_head(z).squeeze(-1),
        }
        if self.use_extended:
            out["standard_logits"] = self.standard_head(z)
            out["minor_tone_logits"] = self.minor_tone_head(z)
            out["rate_cont_logit"] = self.rate_cont_head(z).squeeze(-1)
        return out

    def frequency_from_logits(self, hm_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = torch.softmax(hm_logits, dim=-1)
        freq_norm = (probs * self.bin_norm[None, None, :]).sum(dim=-1)
        return freq_norm, probs

    def decode(
        self,
        out: dict[str, torch.Tensor],
        fs: float | torch.Tensor | np.ndarray,
    ) -> dict[str, torch.Tensor]:
        presence_prob = torch.sigmoid(out["presence_logits"])
        freq_norm, _ = self.frequency_from_logits(out["hm_logits"])
        if isinstance(fs, torch.Tensor):
            fs_t = fs.to(device=freq_norm.device, dtype=freq_norm.dtype).reshape(-1, 1)
        else:
            fs_np = np.asarray(fs, dtype=np.float32)
            fs_t = torch.as_tensor(
                fs_np, device=freq_norm.device, dtype=freq_norm.dtype
            )
            if fs_t.dim() == 1:
                fs_t = fs_t.reshape(-1, 1)
        freq_hz = freq_norm * (fs_t / 2.0)
        index_norm = torch.sigmoid(out["index_logits"])
        index = torch.empty_like(index_norm)
        for j, (lo, hi) in enumerate(INDEX_RANGES):
            index[:, j] = lo + (hi - lo) * index_norm[:, j]
        snr = SNR_RANGE_DB[0] + (SNR_RANGE_DB[1] - SNR_RANGE_DB[0]) * torch.sigmoid(out["snr_logit"])
        rate_prob = torch.softmax(out["rate_logits"], dim=-1)
        rate = rate_prob.argmax(dim=-1)
        encoding_prob = torch.sigmoid(out["encoding_logit"])
        encoding_class = (encoding_prob >= 0.5).to(torch.long)
        result = {
            "presence_prob": presence_prob,
            "freq_hz": freq_hz,
            "freq_norm": freq_norm,
            "index": index,
            "snr_db": snr,
            "rate_prob": rate_prob,
            "rate_class": rate,
            "encoding_prob": encoding_prob,
            "encoding_class": encoding_class,
        }
        if self.use_extended and "standard_logits" in out:
            result["standard_prob"] = torch.softmax(out["standard_logits"], dim=-1)
            result["standard_class"] = result["standard_prob"].argmax(dim=-1)
            mt_prob = torch.softmax(out["minor_tone_logits"], dim=-1)
            result["minor_tone_prob"] = mt_prob
            result["minor_tone_class"] = mt_prob.argmax(dim=-1)
            rc_norm = torch.sigmoid(out["rate_cont_logit"])
            result["rate_cont_norm"] = rc_norm
            result["rate_hz_cont"] = torch.exp(
                LOG_RATE_MIN + rc_norm * (LOG_RATE_MAX - LOG_RATE_MIN)
            )
        return result


# ---------------------------------------------------------------------------
# Perte
# ---------------------------------------------------------------------------
class TCRLoss(nn.Module):
    def __init__(
        self,
        w_presence: float = 1.0,
        w_heatmap: float = 0.5,
        w_freq: float = 0.5,
        w_index: float = 1.0,
        w_snr: float = 0.5,
        w_rate: float = 1.0,
        w_encoding: float = 1.0,
        w_standard: float = 1.0,
        w_minor_tone: float = 1.0,
        w_rate_cont: float = 10.0,
        fs: float = DEFAULT_FS,
    ) -> None:
        super().__init__()
        self.w_presence = w_presence
        self.w_heatmap = w_heatmap
        self.w_freq = w_freq
        self.w_index = w_index
        self.w_snr = w_snr
        self.w_rate = w_rate
        self.w_encoding = w_encoding
        self.w_standard = w_standard
        self.w_minor_tone = w_minor_tone
        self.w_rate_cont = w_rate_cont
        self.fs = float(fs)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor],
        model: TCRNet,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        presence = target["presence"]
        loss_presence = F.binary_cross_entropy_with_logits(out["presence_logits"], presence)

        logp = F.log_softmax(out["hm_logits"], dim=-1)
        hm_target = gaussian_heatmap_target(
            target["freq"], model.n_bins, sigma_bins=model.sigma_bins
        )
        ce = -(hm_target * logp).sum(dim=-1)
        fmask = target["freq_mask"]
        loss_heatmap = (ce * fmask).sum() / fmask.sum().clamp_min(1.0)

        freq_norm, _ = model.frequency_from_logits(out["hm_logits"])
        # Unites de 10 kHz pour garder des gradients d'estimation significatifs.
        # Le Fs peut etre propre a chaque signal du lot.
        if "fs" in target:
            fs_b = target["fs"].to(device=freq_norm.device, dtype=freq_norm.dtype)
        else:
            fs_b = torch.full(
                (freq_norm.shape[0],),
                self.fs,
                device=freq_norm.device,
                dtype=freq_norm.dtype,
            )
        scale = (fs_b.reshape(-1, 1) / 2.0) / 10_000.0
        loss_freq = masked_smooth_l1(
            freq_norm * scale, target["freq"] * scale, fmask, beta=0.5
        )

        idx_pred = torch.sigmoid(out["index_logits"])
        loss_index = masked_smooth_l1(idx_pred, target["index"], target["index_mask"], beta=0.05)

        snr_pred = torch.sigmoid(out["snr_logit"])
        loss_snr = masked_smooth_l1(snr_pred, target["snr"], target["snr_mask"], beta=0.05)

        loss_rate = F.cross_entropy(
            out["rate_logits"],
            target["rate"],
            ignore_index=-1,
        )
        # Un lot peut ne contenir aucun signal TM : toutes les cibles valent -1
        # et la perte serait NaN. On renvoie alors une perte nulle differentiable.
        if not bool((target["rate"] >= 0).any()):
            loss_rate = out["rate_logits"].sum() * 0.0

        if "encoding_mask" in target and "encoding" in target:
            enc_mask = target["encoding_mask"].to(out["encoding_logit"].dtype)
            enc_bce = F.binary_cross_entropy_with_logits(
                out["encoding_logit"], target["encoding"], reduction="none"
            )
            loss_encoding = (enc_bce * enc_mask).sum() / enc_mask.sum().clamp_min(1.0)
        else:
            loss_encoding = out["encoding_logit"].sum() * 0.0

        loss_standard = out["presence_logits"].sum() * 0.0
        loss_minor_tone = loss_standard
        loss_rate_cont = loss_standard
        parts = {
            "presence": float(loss_presence.detach()),
            "heatmap": float(loss_heatmap.detach()),
            "freq": float(loss_freq.detach()),
            "index": float(loss_index.detach()),
            "snr": float(loss_snr.detach()),
            "rate": float(loss_rate.detach()),
            "encoding": float(loss_encoding.detach()),
        }
        total = (
            self.w_presence * loss_presence
            + self.w_heatmap * loss_heatmap
            + self.w_freq * loss_freq
            + self.w_index * loss_index
            + self.w_snr * loss_snr
            + self.w_rate * loss_rate
            + self.w_encoding * loss_encoding
        )
        if model.use_extended and "standard_logits" in out:
            std_mask = target.get("standard_mask")
            if std_mask is not None and bool((std_mask > 0).any()):
                ce_std = F.cross_entropy(
                    out["standard_logits"], target["standard"], reduction="none"
                )
                std_mask = std_mask.to(ce_std.dtype)
                loss_standard = (ce_std * std_mask).sum() / std_mask.sum().clamp_min(1.0)
            mt_mask = target.get("minor_tone_mask")
            loss_minor_tone = out["minor_tone_logits"].sum() * 0.0
            if mt_mask is not None and bool((mt_mask > 0).any()):
                ce_mt = F.cross_entropy(
                    out["minor_tone_logits"], target["minor_tone"], reduction="none"
                )
                mt_mask = mt_mask.to(ce_mt.dtype)
                loss_minor_tone = (ce_mt * mt_mask).sum() / mt_mask.sum().clamp_min(1.0)
            rc_mask = target.get("rate_cont_mask")
            loss_rate_cont = out["rate_cont_logit"].sum() * 0.0
            if rc_mask is not None and bool((rc_mask > 0).any()):
                rc_pred = torch.sigmoid(out["rate_cont_logit"])
                loss_rate_cont = masked_smooth_l1(
                    rc_pred, target["rate_cont"], rc_mask, beta=0.01
                )
            total = (
                total
                + self.w_standard * loss_standard
                + self.w_minor_tone * loss_minor_tone
                + self.w_rate_cont * loss_rate_cont
            )
            parts.update(
                {
                    "standard": float(loss_standard.detach()),
                    "minor_tone": float(loss_minor_tone.detach()),
                    "rate_cont": float(loss_rate_cont.detach()),
                }
            )
        return total, parts


# ---------------------------------------------------------------------------
# Split, entrainement, prediction
# ---------------------------------------------------------------------------
def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Choisit le peripherique de calcul : GPU CUDA par defaut si disponible."""
    if device is None or str(device).lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA demande mais non disponible : verifier le pilote NVIDIA et "
            "installer PyTorch avec CUDA (voir README.md)."
        )
    if dev.type == "cuda" and dev.index is not None and dev.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"GPU cuda:{dev.index} demande mais seulement {torch.cuda.device_count()} GPU disponible(s)."
        )
    if dev.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS demande mais non disponible sur cette machine.")
    return dev


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split(
    labels: dict[str, np.ndarray], val_frac: float = 0.15, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split train/validation stratifie par type de signal."""
    cases = np.asarray(labels["case"])
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for case in np.unique(cases):
        idx = np.where(cases == case)[0]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        if len(idx) > 1:
            n_val = max(1, min(n_val, len(idx) - 1))
        else:
            n_val = 0
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.asarray(sorted(train_idx)), np.asarray(sorted(val_idx))


def make_datasets(
    dataset: dict[str, Any],
    val_frac: float = 0.15,
    seed: int = 0,
    symbol_rates: tuple[int, ...] | None = None,
) -> tuple[TCRSpectrumDataset, TCRSpectrumDataset, dict[str, float], np.ndarray, np.ndarray]:
    train_idx, val_idx = stratified_split(dataset["labels"], val_frac=val_frac, seed=seed)
    train_ds = TCRSpectrumDataset(dataset, indices=train_idx, symbol_rates=symbol_rates)
    val_ds = TCRSpectrumDataset(
        dataset, indices=val_idx, norm=train_ds.norm, symbol_rates=train_ds.symbol_rates
    )
    return train_ds, val_ds, train_ds.norm, train_idx, val_idx


def validation_score(
    pred: dict[str, np.ndarray], raw: dict[str, np.ndarray]
) -> dict[str, float]:
    """Score composite de validation (plus haut = meilleur).

    La perte totale est dominee par la carte de chaleur et fluctue peu ; ce
    score equilibre les taches (presences, frequences, indices, SNR, debit
    discret/continu, codage, norme, ton mineur) pour choisir le meilleur modele.
    """
    pres_t = np.asarray(raw["carrier_present"], dtype=np.int64)
    pres_t = np.stack(
        [
            pres_t,
            np.asarray(raw["tm_present"], dtype=np.int64),
            np.asarray(raw["major_present"], dtype=np.int64),
            np.asarray(raw["minor_present"], dtype=np.int64),
        ],
        axis=1,
    ).astype(bool)
    pres_p = np.asarray(pred["presence_prob"]) >= 0.5
    presence_acc = float(np.mean(pres_p == pres_t)) if pres_t.size else math.nan

    freq_t = np.stack(
        [
            np.asarray(raw[k], dtype=np.float64)
            for k in (
                "carrier_offset_hz",
                "tm_subcarrier_hz",
                "major_freq_hz",
                "minor_freq_hz",
            )
        ],
        axis=1,
    )
    freq_p = np.asarray(pred["freq_hz"], dtype=np.float64)
    fm = pres_t & np.isfinite(freq_t)
    freq_ok = (
        float(np.mean(np.abs(freq_p[fm] - freq_t[fm]) < 1000.0))
        if fm.any()
        else math.nan
    )

    idx_t = np.stack(
        [
            np.asarray(raw[k], dtype=np.float64)
            for k in ("tm_mod_index", "major_mod_index", "minor_mod_index")
        ],
        axis=1,
    )
    idx_p = np.asarray(pred["index"], dtype=np.float64)
    im = pres_t[:, 1:] & np.isfinite(idx_t)
    idx_mae = float(np.mean(np.abs(idx_p[im] - idx_t[im]))) if im.any() else math.nan

    snr_t = np.asarray(raw["snr_db"], dtype=np.float64)
    snr_p = np.asarray(pred["snr_db"], dtype=np.float64)
    sm = np.isfinite(snr_t)
    snr_ok = (
        float(np.mean(np.abs(snr_p[sm] - snr_t[sm]) < 1.5))
        if sm.any()
        else math.nan
    )

    # Debit discret ESA.
    if "rate_class" in pred:
        rate_t = np.asarray(raw["tm_symbol_rate"], dtype=np.float64)
        rates = np.asarray(
            [32768, 16384, 8192, 4096, 2048], dtype=np.float64
        )
        # La classification discrete n'est applicable qu'aux debits ESA connus.
        std_raw = raw.get("standard")
        is_esa = (
            np.asarray(std_raw).astype(str) == "ESA"
            if std_raw is not None
            else np.ones(len(rate_t), dtype=bool)
        )
        true_cls = np.argmin(np.abs(rate_t[:, None] - rates[None, :]), axis=1)
        rm = pres_t[:, 1] & is_esa & np.isin(rate_t, rates)
        rate_acc = (
            float(np.mean(np.asarray(pred["rate_class"])[rm] == true_cls[rm]))
            if rm.any()
            else math.nan
        )
    else:
        rate_acc = math.nan

    # Debit continu dentro de +/-20 %.
    if "rate_hz_cont" in pred:
        rc_p = np.asarray(pred["rate_hz_cont"], dtype=np.float64)
        rc_t = np.asarray(raw["tm_symbol_rate"], dtype=np.float64)
        rcm = pres_t[:, 1] & np.isfinite(rc_t) & (rc_t > 0)
        rel = np.abs(rc_p[rcm] / rc_t[rcm] - 1.0)
        rc_ok = float(np.mean(rel <= 0.20)) if rcm.any() else math.nan
    else:
        rc_ok = math.nan

    enc_raw = np.asarray(raw.get("tm_sp", np.full(pres_t.shape[0], -1)), dtype=np.int64)
    enc_t = (enc_raw == 1).astype(np.int64)
    em = pres_t[:, 1] & ((enc_raw == 0) | (enc_raw == 1))
    if "encoding_class" in pred:
        enc_acc = (
            float(np.mean(np.asarray(pred["encoding_class"])[em] == enc_t[em]))
            if em.any()
            else math.nan
        )
    else:
        enc_acc = math.nan

    std_raw = np.asarray(raw.get("standard", np.full(pres_t.shape[0], "ESA"))).astype(str)
    std_t = np.array([STANDARDS.index(v) if v in STANDARDS else 0 for v in std_raw])
    informative = pres_t[:, 2] | pres_t[:, 3]
    std_m = pres_t[:, 0] & informative
    if "standard_class" in pred:
        std_acc = (
            float(np.mean(np.asarray(pred["standard_class"])[std_m] == std_t[std_m]))
            if std_m.any()
            else math.nan
        )
    else:
        std_acc = math.nan

    mt_raw = np.asarray(raw.get("minor_tone_class", np.full(pres_t.shape[0], -1)), dtype=np.int64)
    mt_m = pres_t[:, 3] & (std_t == STANDARDS.index("Intelsat")) & (mt_raw >= 0)
    if "minor_tone_class" in pred:
        mt_acc = (
            float(np.mean(np.asarray(pred["minor_tone_class"])[mt_m] == mt_raw[mt_m]))
            if mt_m.any()
            else math.nan
        )
    else:
        mt_acc = math.nan

    parts = {
        "presence": presence_acc,
        "freq": freq_ok,
        "index": idx_mae,
        "snr": snr_ok,
        "rate": rate_acc,
        "rate_cont": rc_ok,
        "encoding": enc_acc,
        "standard": std_acc,
        "minor_tone": mt_acc,
    }
    # Score : moyenne des criteres disponibles (indice/MAE converti en score).
    terms = [
        presence_acc,
        freq_ok,
        snr_ok,
        rate_acc,
        rc_ok,
        enc_acc,
        std_acc,
        mt_acc,
    ]
    terms = [v for v in terms if np.isfinite(v)]
    if np.isfinite(idx_mae):
        terms.append(float(max(0.0, 1.0 - idx_mae / 0.3)))
    return {"score": float(np.mean(terms)) if terms else 0.0, **parts}


def train_model(
    train_ds: TCRSpectrumDataset,
    val_ds: TCRSpectrumDataset,
    out_dir: str | Path,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 60,
    seed: int = 0,
    device: str | torch.device | None = None,
    verbose: bool = True,
    local_channels: int = 32,
    global_channels: int = 64,
    hidden: int = 128,
    dropout: float = 0.15,
    sigma_bins: float = 2.0,
) -> dict[str, Any]:
    set_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    pin_memory = device.type == "cuda"

    model_kwargs = dict(
        n_bins=train_ds.n_fft,
        n_rates=len(train_ds.symbol_rates),
        local_channels=local_channels,
        global_channels=global_channels,
        hidden=hidden,
        dropout=dropout,
        sigma_bins=sigma_bins,
        n_video_bins=train_ds.n_video_bins,
        use_video=True,
        use_extended=True,
    )
    model = TCRNet(**model_kwargs).to(device)
    criterion = TCRLoss(fs=train_ds.fs)
    if verbose:
        gpu_name = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
        print(f"Peripherique d'entrainement : {device}{gpu_name}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_memory)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.01
    )

    history: list[dict[str, float]] = []
    best_val = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_parts: dict[str, float] = {}
        n_train = 0
        for x, target in train_loader:
            x = x.to(device, non_blocking=True)
            target = {k: v.to(device, non_blocking=True) for k, v in target.items()}
            outputs = model(x, target.get("video"))
            loss, parts = criterion(outputs, target, model)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += float(loss.detach()) * len(x)
            n_train += len(x)
            for k, v in parts.items():
                train_parts[k] = train_parts.get(k, 0.0) + v * len(x)
        train_loss /= max(1, n_train)
        for k in train_parts:
            train_parts[k] /= max(1, n_train)

        model.eval()
        val_loss = 0.0
        val_parts: dict[str, float] = {}
        n_val = 0
        val_pred_parts: dict[str, list[np.ndarray]] = {}
        with torch.no_grad():
            for x, target in val_loader:
                x = x.to(device, non_blocking=True)
                target = {k: v.to(device, non_blocking=True) for k, v in target.items()}
                outputs = model(x, target.get("video"))
                loss, parts = criterion(outputs, target, model)
                val_loss += float(loss.detach()) * len(x)
                n_val += len(x)
                for k, v in parts.items():
                    val_parts[k] = val_parts.get(k, 0.0) + v * len(x)
                if "fs" in target:
                    dec = model.decode(outputs, target["fs"])
                    for k, v in dec.items():
                        val_pred_parts.setdefault(k, []).append(
                            v.detach().cpu().numpy()
                        )
        val_loss /= max(1, n_val)
        for k in val_parts:
            val_parts[k] /= max(1, n_val)
        val_pred = {
            k: np.concatenate(v, axis=0) for k, v in val_pred_parts.items() if v
        }
        val_scores = (
            validation_score(val_pred, val_ds.raw_labels)
            if val_pred
            else {"score": 0.0}
        )

        scheduler.step()
        val_score = float(val_scores.get("score", 0.0))
        record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_score": val_score,
            **{f"train_{k}": v for k, v in train_parts.items()},
            **{f"val_{k}": v for k, v in val_scores.items() if k != "score"},
            **{f"val_loss_{k}": v for k, v in val_parts.items()},
        }
        history.append(record)

        improved = (val_score > best_val + 1e-5) or (
            abs(val_score - best_val) <= 1e-5 and val_loss < best_val_loss - 1e-6
        )
        if improved:
            best_val = val_score
            best_val_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_kwargs": model_kwargs,
                    "norm": train_ds.norm,
                    "fs": train_ds.fs,
                    "fs_range": (
                        [
                            float(np.min(train_ds.fs_values)),
                            float(np.max(train_ds.fs_values)),
                        ]
                        if len(train_ds.fs_values)
                        else [float(train_ds.fs), float(train_ds.fs)]
                    ),
                    "n_fft": train_ds.n_fft,
                    "symbol_rates": train_ds.symbol_rates,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_score": val_score,
                    "best_val_score": val_score,
                },
                out / "detector.pt",
            )
        else:
            bad_epochs += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs or bad_epochs == 0):
            print(
                f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                f"score {val_score:.3f}  best {best_val:.3f} @ {best_epoch}  "
                f"lr {record['lr']:.2e}  ({time.time() - t_start:.0f}s)",
                flush=True,
            )

        if bad_epochs >= patience:
            if verbose:
                print(f"early stopping a l'epoque {epoch} (meilleure : {best_epoch})")
            break

    history_path = out / "history.json"
    elapsed = time.time() - t_start
    history_path.write_text(
        json.dumps(
            {
                "history": history,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_score": best_val,
                "device": str(device),
                "train_time_s": elapsed,
                "model_kwargs": model_kwargs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "normalization.json").write_text(
        json.dumps(
            {
                "mean": train_ds.norm["mean"],
                "std": train_ds.norm["std"],
                "video_mean": train_ds.norm.get("video_mean"),
                "video_std": train_ds.norm.get("video_std"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Recharge le meilleur modele.
    checkpoint = torch.load(out / "detector.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_score": best_val,
        "checkpoint": out / "detector.pt",
        "device": device,
        "train_time_s": elapsed,
    }


def load_model(path: str | Path, device: str | torch.device | None = None) -> tuple[TCRNet, dict[str, Any]]:
    device = resolve_device(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint["state_dict"]
    kwargs = dict(checkpoint["model_kwargs"])
    # Retrocompatibilite : les anciens checkpoints n'ont pas les branches
    # video / standard / debit continu.
    has_video = any(k.startswith("video_branch.") for k in state)
    has_extended = "standard_head.weight" in state
    kwargs.setdefault("use_video", bool(has_video))
    kwargs.setdefault("use_extended", bool(has_extended))
    kwargs.setdefault("n_video_bins", VIDEO_N_BINS)
    model = TCRNet(**kwargs).to(device)
    has_encoding = "encoding_head.weight" in state
    full_match = (
        has_encoding
        and (not kwargs["use_video"] or has_video)
        and (not kwargs["use_extended"] or has_extended)
    )
    model.load_state_dict(state, strict=full_match)
    checkpoint["has_encoding"] = bool(has_encoding)
    checkpoint["has_video"] = bool(has_video)
    checkpoint["has_extended"] = bool(has_extended)
    checkpoint["model_kwargs"] = kwargs
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def predict_dataset(
    model: TCRNet,
    dataset: TCRSpectrumDataset,
    batch_size: int = 64,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    device = resolve_device(device)
    model = model.to(device)
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    base_keys = (
        "presence_prob",
        "freq_hz",
        "index",
        "snr_db",
        "rate_prob",
        "rate_class",
        "encoding_prob",
        "encoding_class",
    )
    ext_keys = ("standard_prob", "standard_class", "minor_tone_prob",
                "minor_tone_class", "rate_cont_norm", "rate_hz_cont")
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in base_keys}
    chunks.update({k: [] for k in ext_keys})
    seen_ext: set[str] = set()
    for x, target in loader:
        x = x.to(device, non_blocking=True)
        video = target.get("video")
        if video is not None:
            video = video.to(device, non_blocking=True)
        fs_b = target.get("fs")
        if fs_b is not None:
            fs_b = fs_b.to(device, non_blocking=True)
        out = model(x, video)
        dec = model.decode(out, fs_b if fs_b is not None else dataset.fs_values)
        for k in base_keys:
            chunks[k].append(dec[k].detach().cpu().numpy())
        for k in ext_keys:
            if k in dec:
                seen_ext.add(k)
                chunks[k].append(dec[k].detach().cpu().numpy())
    pred = {k: np.concatenate(chunks[k], axis=0) for k in base_keys}
    for k in ext_keys:
        if k in seen_ext:
            pred[k] = np.concatenate(chunks[k], axis=0)
    pred["freq_hz"] = pred["freq_hz"].astype(np.float64)
    pred["presence_prob"] = pred["presence_prob"].astype(np.float64)
    pred["index"] = pred["index"].astype(np.float64)
    pred["snr_db"] = pred["snr_db"].astype(np.float64)
    pred["encoding_prob"] = pred["encoding_prob"].astype(np.float64)
    pred["encoding_class"] = pred["encoding_class"].astype(np.int64)
    if "standard_class" in pred:
        pred["standard_class"] = pred["standard_class"].astype(np.int64)
        pred["minor_tone_class"] = pred["minor_tone_class"].astype(np.int64)
        pred["standard_prob"] = pred["standard_prob"].astype(np.float64)
        pred["minor_tone_prob"] = pred["minor_tone_prob"].astype(np.float64)
        pred["rate_hz_cont"] = pred["rate_hz_cont"].astype(np.float64)
        pred["rate_cont_norm"] = pred["rate_cont_norm"].astype(np.float64)
    return pred


# ---------------------------------------------------------------------------
# Metriques d'evaluation
# ---------------------------------------------------------------------------
FREQ_KEYS = {
    "carrier": "carrier_offset_hz",
    "tm": "tm_subcarrier_hz",
    "major": "major_freq_hz",
    "minor": "minor_freq_hz",
}
REL_FREQ_KEYS = {
    "tm": "tm_subcarrier_rel_hz",
    "major": "major_freq_rel_hz",
    "minor": "minor_freq_rel_hz",
}


def error_stats(err: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    err = np.asarray(err, dtype=np.float64)
    if mask is not None:
        err = err[np.asarray(mask, dtype=bool)]
    err = err[np.isfinite(err)]
    if err.size == 0:
        return {
            "n": 0,
            "mae": math.nan,
            "rmse": math.nan,
            "bias": math.nan,
            "std": math.nan,
            "median_abs": math.nan,
            "p95_abs": math.nan,
            "max_abs": math.nan,
        }
    abs_err = np.abs(err)
    return {
        "n": int(err.size),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(err.mean()),
        "std": float(err.std()),
        "median_abs": float(np.median(abs_err)),
        "p95_abs": float(np.percentile(abs_err, 95)),
        "max_abs": float(abs_err.max()),
    }


def _presence_stats(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    yhat = (np.asarray(prob) >= threshold).astype(np.int64)
    tn = int(np.sum((y == 0) & (yhat == 0)))
    fp = int(np.sum((y == 0) & (yhat == 1)))
    fn = int(np.sum((y == 1) & (yhat == 0)))
    tp = int(np.sum((y == 1) & (yhat == 1)))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    accuracy = (tp + tn) / max(1, len(y))
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    auc = math.nan
    if len(np.unique(y)) == 2:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y, prob))
    return {
        "n": int(len(y)),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float(0.5 * (recall + specificity)),
        "roc_auc": auc,
        "confusion": [[tn, fp], [fn, tp]],
    }


def evaluate_predictions(
    pred: dict[str, np.ndarray],
    raw: dict[str, np.ndarray],
    fs: float,
    symbol_rates: tuple[int, ...],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calcule toutes les metriques de detection et d'estimation."""
    n = len(pred["presence_prob"])
    out: dict[str, Any] = {
        "n": int(n),
        "threshold": float(threshold),
        "presence": {},
        "frequency": {},
        "index": {},
        "snr": {},
        "rate": {},
        "encoding": {},
        "standard": {},
        "minor_tone": {},
        "rate_cont": {},
        "joint": {},
        "per_case": {},
        "per_standard": {},
        "per_snr": {},
    }

    presence_true = np.stack(
        [np.asarray(raw[f"{name}_present"], dtype=np.int64) for name in COMPONENTS], axis=1
    )
    presence_hat = (pred["presence_prob"] >= threshold).astype(np.int64)
    for j, name in enumerate(COMPONENTS):
        out["presence"][name] = _presence_stats(
            presence_true[:, j], pred["presence_prob"][:, j], threshold
        )

    # Frequences absolues ------------------------------------------------------
    for j, name in enumerate(COMPONENTS):
        key = FREQ_KEYS[name]
        true = np.asarray(raw[key], dtype=np.float64)
        est = pred["freq_hz"][:, j]
        mask = presence_true[:, j].astype(bool) & np.isfinite(true)
        mask_det = mask & (presence_hat[:, j] == 1)
        out["frequency"][name] = {
            "abs": error_stats(est - true, mask),
            "abs_detected": error_stats(est - true, mask_det),
        }
        if name in REL_FREQ_KEYS:
            true_rel = np.asarray(raw[REL_FREQ_KEYS[name]], dtype=np.float64)
            est_rel = est - pred["freq_hz"][:, 0]
            mask_rel = (
                mask
                & np.isfinite(true_rel)
                & presence_true[:, 0].astype(bool)
            )
            mask_rel_det = mask_rel & (presence_hat[:, j] == 1) & (presence_hat[:, 0] == 1)
            out["frequency"][name]["rel"] = error_stats(est_rel - true_rel, mask_rel)
            out["frequency"][name]["rel_detected"] = error_stats(
                est_rel - true_rel, mask_rel_det
            )

    # Indices de modulation ----------------------------------------------------
    for j, name in enumerate(INDEX_NAMES):
        true = np.asarray(raw[f"{name}_mod_index"], dtype=np.float64)
        est = pred["index"][:, j]
        mask = presence_true[:, j + 1].astype(bool) & np.isfinite(true)
        mask_det = mask & (presence_hat[:, j + 1] == 1)
        out["index"][name] = {
            "all": error_stats(est - true, mask),
            "detected": error_stats(est - true, mask_det),
        }

    # SNR ----------------------------------------------------------------------
    true_snr = np.asarray(raw["snr_db"], dtype=np.float64)
    mask_snr = presence_true[:, 0].astype(bool) & np.isfinite(true_snr)
    out["snr"] = error_stats(pred["snr_db"] - true_snr, mask_snr)

    # Norme (ESA/ECSS vs Intelsat/COMSAT) --------------------------------------
    if "standard" in raw:
        std_names = np.asarray(raw["standard"]).astype(str)
    else:
        std_names = np.full(n, "ESA", dtype=object)
    is_esa = std_names == "ESA"
    is_intelsat = std_names == "Intelsat"
    # La norme n'est identifiable que si un ton specifique est present (majeur
    # ou mineur) : un signal a porteuse pure ou TM seule est ambigu.
    mask_std = (
        presence_true[:, 0].astype(bool)
        & (presence_true[:, 2].astype(bool) | presence_true[:, 3].astype(bool))
        & np.isin(std_names, ["ESA", "Intelsat"])
    )
    if "standard_class" in pred:
        std_pred = np.asarray(pred["standard_class"], dtype=np.int64)
        std_prob = np.asarray(pred.get("standard_prob", np.full((n, 2), 0.5)), dtype=np.float64)
        std_true = np.array(
            [STANDARDS.index(v) if v in STANDARDS else -1 for v in std_names],
            dtype=np.int64,
        )
        if mask_std.any() and (std_true[mask_std] >= 0).all():
            from sklearn.metrics import confusion_matrix

            cm_std = confusion_matrix(
                std_true[mask_std], std_pred[mask_std], labels=np.arange(len(STANDARDS))
            )
            per_std_cls = {}
            for i, name in enumerate(STANDARDS):
                m = mask_std & (std_true == i)
                per_std_cls[name] = {
                    "n": int(m.sum()),
                    "recall": float(np.mean(std_pred[m] == i)) if m.any() else math.nan,
                }
            out["standard"] = {
                "n": int(mask_std.sum()),
                "accuracy": float(np.mean(std_pred[mask_std] == std_true[mask_std])),
                "confusion": cm_std.tolist(),
                "labels": list(STANDARDS),
                "per_class": per_std_cls,
            }
        else:
            out["standard"] = {"n": 0, "accuracy": math.nan, "confusion": [],
                               "labels": list(STANDARDS), "per_class": {}}
    else:
        std_pred = np.zeros(n, dtype=np.int64)
        std_prob = np.tile(np.array([0.5, 0.5]), (n, 1))
        out["standard"] = {"n": 0, "accuracy": math.nan, "confusion": [],
                           "labels": list(STANDARDS), "per_class": {}}
    std_ok = np.ones(n, dtype=bool)
    if "standard_class" in pred:
        std_true_all = np.array(
            [STANDARDS.index(v) if v in STANDARDS else 0 for v in std_names],
            dtype=np.int64,
        )
        std_ok[mask_std] = std_pred[mask_std] == std_true_all[mask_std]

    # Ton mineur Intelsat (3968 / 283.45 / 35.4 Hz) --------------------------
    if "minor_tone_class" in raw:
        mt_raw = np.asarray(raw["minor_tone_class"], dtype=np.int64)
    else:
        mt_raw = np.full(n, -1, dtype=np.int64)
    mask_mt = (
        presence_true[:, 3].astype(bool)
        & is_intelsat
        & (mt_raw >= 0)
        & (mt_raw < len(INTELSAT_MINOR_TONES_HZ))
    )
    if "minor_tone_class" in pred and mask_mt.any():
        from sklearn.metrics import confusion_matrix

        mt_pred = np.asarray(pred["minor_tone_class"], dtype=np.int64)
        cm_mt = confusion_matrix(
            mt_raw[mask_mt], mt_pred[mask_mt], labels=np.arange(len(INTELSAT_MINOR_TONES_HZ))
        )
        per_mt = {}
        for i, lab in enumerate(INTELSAT_MINOR_LABELS):
            m = mask_mt & (mt_raw == i)
            per_mt[str(lab)] = {
                "n": int(m.sum()),
                "recall": float(np.mean(mt_pred[m] == i)) if m.any() else math.nan,
            }
        out["minor_tone"] = {
            "n": int(mask_mt.sum()),
            "accuracy": float(np.mean(mt_pred[mask_mt] == mt_raw[mask_mt])),
            "confusion": cm_mt.tolist(),
            "labels": [str(v) for v in INTELSAT_MINOR_LABELS],
            "freqs_hz": [float(v) for v in INTELSAT_MINOR_TONES_HZ],
            "per_class": per_mt,
        }
    else:
        mt_pred = np.zeros(n, dtype=np.int64)
        out["minor_tone"] = {
            "n": 0,
            "accuracy": math.nan,
            "confusion": [],
            "labels": [str(v) for v in INTELSAT_MINOR_LABELS],
            "freqs_hz": [float(v) for v in INTELSAT_MINOR_TONES_HZ],
            "per_class": {},
        }
    mt_ok = np.ones(n, dtype=bool)
    if "minor_tone_class" in pred and mask_mt.any():
        mt_ok[mask_mt] = mt_pred[mask_mt] == mt_raw[mask_mt]

    # Debit symbole discret (ESA) et continu (toutes normes) -------------------
    rate_map = {int(r): i for i, r in enumerate(symbol_rates)}
    true_rate = np.asarray(raw["tm_symbol_rate"], dtype=np.float64)
    true_cls = np.full(n, -1, dtype=np.int64)
    for i, r in enumerate(true_rate):
        if np.isfinite(r) and abs(float(r) - round(float(r))) < 1e-3:
            true_cls[i] = rate_map.get(int(round(float(r))), -1)
    # La classification discrete a 5 classes est propre a ESA/ECSS.
    mask_rate_esa = presence_true[:, 1].astype(bool) & is_esa & (true_cls >= 0)
    pred_cls = pred["rate_class"].astype(np.int64)
    if mask_rate_esa.any():
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(
            true_cls[mask_rate_esa],
            pred_cls[mask_rate_esa],
            labels=np.arange(len(symbol_rates)),
        )
        per_class = {}
        for i, r in enumerate(symbol_rates):
            m = mask_rate_esa & (true_cls == i)
            per_class[str(int(r))] = {
                "n": int(m.sum()),
                "recall": float(np.mean(pred_cls[m] == i)) if m.any() else math.nan,
            }
        out["rate"] = {
            "n": int(mask_rate_esa.sum()),
            "accuracy": float(
                np.mean(pred_cls[mask_rate_esa] == true_cls[mask_rate_esa])
            ),
            "confusion": cm.tolist(),
            "labels": [int(r) for r in symbol_rates],
            "per_class": per_class,
        }
    else:
        out["rate"] = {"n": 0, "accuracy": math.nan, "confusion": [],
                       "labels": [int(r) for r in symbol_rates], "per_class": {}}

    # Debit continu (regression log-frequence, valable ESA et Intelsat).
    mask_rc = (
        presence_true[:, 1].astype(bool)
        & np.isfinite(true_rate)
        & (true_rate > 0)
    )
    if "rate_hz_cont" in pred:
        rc_pred = np.asarray(pred["rate_hz_cont"], dtype=np.float64)
        rel_err = (rc_pred - true_rate) / np.maximum(true_rate, 1e-9)
        log_err = np.log10(np.maximum(rc_pred, 1e-9) / np.maximum(true_rate, 1e-9))
        within = np.abs(rel_err) <= RATE_REL_TOLERANCE
        out["rate_cont"] = {
            "n": int(mask_rc.sum()),
            "relative": error_stats(rel_err, mask_rc),
            "log10": error_stats(log_err, mask_rc),
            "within_10pct": float(np.mean(within[mask_rc])) if mask_rc.any() else math.nan,
            "mae_hz": float(np.mean(np.abs(rc_pred[mask_rc] - true_rate[mask_rc])))
            if mask_rc.any() else math.nan,
        }
        for label, sel_std in (("ESA", is_esa), ("Intelsat", is_intelsat)):
            m = mask_rc & sel_std
            out["rate_cont"][label] = {
                "n": int(m.sum()),
                "mae_log10": float(np.mean(np.abs(log_err[m]))) if m.any() else math.nan,
                "within_10pct": float(np.mean(within[m])) if m.any() else math.nan,
            }
    else:
        rc_pred = np.full(n, math.nan)
        rel_err = np.full(n, math.nan)
        within = np.zeros(n, dtype=bool)
        out["rate_cont"] = {
            "n": int(mask_rc.sum()),
            "relative": error_stats(rel_err, mask_rc),
            "log10": error_stats(np.full(n, math.nan), mask_rc),
            "within_10pct": math.nan,
            "mae_hz": math.nan,
            "ESA": {"n": 0, "mae_log10": math.nan, "within_10pct": math.nan},
            "Intelsat": {"n": 0, "mae_log10": math.nan, "within_10pct": math.nan},
        }

    # Codage TM (NRZ vs SP / Manchester) --------------------------------------
    if "tm_sp" in raw:
        enc_true_raw = np.asarray(raw["tm_sp"], dtype=np.int64)
    else:
        enc_true_raw = np.full(n, -1, dtype=np.int64)
    mask_enc = (presence_true[:, 1].astype(bool)) & (
        (enc_true_raw == 0) | (enc_true_raw == 1)
    )
    enc_true = (enc_true_raw == 1).astype(np.int64)
    if "encoding_class" in pred:
        enc_pred = np.asarray(pred["encoding_class"], dtype=np.int64)
    else:
        enc_pred = np.zeros(n, dtype=np.int64)
    if "encoding_prob" in pred:
        enc_prob = np.asarray(pred["encoding_prob"], dtype=np.float64)
    else:
        enc_prob = np.full(n, 0.5, dtype=np.float64)
    if mask_enc.any():
        from sklearn.metrics import confusion_matrix

        y_enc = enc_true[mask_enc]
        yh_enc = enc_pred[mask_enc]
        cm_enc = confusion_matrix(y_enc, yh_enc, labels=[0, 1])
        acc_enc = float(np.mean(y_enc == yh_enc))
        rec_nrz = float(np.mean(yh_enc[y_enc == 0] == 0)) if np.any(y_enc == 0) else math.nan
        rec_sp = float(np.mean(yh_enc[y_enc == 1] == 1)) if np.any(y_enc == 1) else math.nan
        auc_enc = math.nan
        if len(np.unique(y_enc)) == 2:
            from sklearn.metrics import roc_auc_score

            auc_enc = float(roc_auc_score(y_enc, enc_prob[mask_enc]))
        per_code: dict[str, Any] = {}
        if "tm_encoding" in raw:
            codes = np.asarray(raw["tm_encoding"]).astype(str)
            for code in ("NRZ-L", "NRZ-M", "SP-L"):
                mc = mask_enc & (codes == code)
                if mc.any():
                    per_code[code] = {
                        "n": int(mc.sum()),
                        "accuracy": float(
                            np.mean(enc_pred[mc] == enc_true[mc])
                        ),
                        "prob_sp_mean": float(np.mean(enc_prob[mc])),
                    }
        bal_acc = (
            float(0.5 * (rec_nrz + rec_sp))
            if math.isfinite(rec_nrz) and math.isfinite(rec_sp)
            else math.nan
        )
        out["encoding"] = {
            "n": int(mask_enc.sum()),
            "accuracy": acc_enc,
            "balanced_accuracy": bal_acc,
            "roc_auc": auc_enc,
            "confusion": cm_enc.tolist(),
            "labels": ["NRZ", "SP"],
            "per_class": {
                "NRZ": {
                    "n": int(np.sum(y_enc == 0)),
                    "recall": rec_nrz,
                },
                "SP": {
                    "n": int(np.sum(y_enc == 1)),
                    "recall": rec_sp,
                },
            },
            "per_code": per_code,
        }
    else:
        out["encoding"] = {
            "n": 0,
            "accuracy": math.nan,
            "balanced_accuracy": math.nan,
            "roc_auc": math.nan,
            "confusion": [],
            "labels": ["NRZ", "SP"],
            "per_class": {},
            "per_code": {},
        }

    # Metriques conjointes -----------------------------------------------------
    all_presence_ok = np.all(presence_hat == presence_true, axis=1)
    rate_ok = np.ones(n, dtype=bool)
    has_tm = presence_true[:, 1].astype(bool)
    # ESA : classe discrete ; Intelsat (et ESA si pas de classe) : debit continu.
    rate_ok[has_tm & is_esa] = pred_cls[has_tm & is_esa] == true_cls[has_tm & is_esa]
    if "rate_hz_cont" in pred:
        other = has_tm & (~is_esa)
        rate_ok[other] = within[other]
    encoding_ok = np.ones(n, dtype=bool)
    encoding_ok[mask_enc] = enc_pred[mask_enc] == enc_true[mask_enc]
    out["joint"]["all_presence_correct"] = float(np.mean(all_presence_ok))
    out["joint"]["all_presence_and_rate_correct"] = float(
        np.mean(all_presence_ok & rate_ok)
    )
    out["joint"]["encoding_correct"] = float(np.mean(encoding_ok))
    out["joint"]["all_presence_rate_encoding_correct"] = float(
        np.mean(all_presence_ok & rate_ok & encoding_ok)
    )
    out["joint"]["standard_correct"] = (
        float(np.mean(std_ok[mask_std])) if mask_std.any() else math.nan
    )
    out["joint"]["minor_tone_correct"] = (
        float(np.mean(mt_ok[mask_mt])) if mask_mt.any() else math.nan
    )
    out["joint"]["all_presence_rate_encoding_standard_correct"] = float(
        np.mean(all_presence_ok & rate_ok & encoding_ok & std_ok)
    )

    freq_ok = np.ones(n, dtype=bool)
    for j, name in enumerate(COMPONENTS):
        true = np.asarray(raw[FREQ_KEYS[name]], dtype=np.float64)
        ok = np.abs(pred["freq_hz"][:, j] - true) < 1000.0
        ok |= ~np.isfinite(true)
        freq_ok &= ok
    index_ok = np.ones(n, dtype=bool)
    for j, name in enumerate(INDEX_NAMES):
        true = np.asarray(raw[f"{name}_mod_index"], dtype=np.float64)
        ok = np.abs(pred["index"][:, j] - true) < 0.10
        ok |= ~np.isfinite(true)
        index_ok &= ok
    snr_ok = np.ones(n, dtype=bool)
    ok = np.abs(pred["snr_db"] - true_snr) < 1.0
    ok |= ~np.isfinite(true_snr)
    snr_ok &= ok
    out["joint"]["full_success"] = float(
        np.mean(
            all_presence_ok
            & rate_ok
            & encoding_ok
            & std_ok
            & mt_ok
            & freq_ok
            & index_ok
            & snr_ok
        )
    )
    out["joint"]["rate_correct"] = (
        float(np.mean(rate_ok[has_tm])) if has_tm.any() else math.nan
    )
    out["joint"]["frequency_under_1khz"] = float(np.mean(freq_ok))
    out["joint"]["index_under_0p1rad"] = float(np.mean(index_ok))
    out["joint"]["snr_under_1db"] = float(np.mean(snr_ok))

    # Detail par type de signal ------------------------------------------------
    cases = np.asarray(raw["case"])
    for case in np.unique(cases):
        sel = cases == case
        item: dict[str, Any] = {"n": int(sel.sum())}
        item["presence_correct"] = float(np.mean(all_presence_ok[sel]))
        item["frequency_mae_hz"] = {}
        for j, name in enumerate(COMPONENTS):
            true = np.asarray(raw[FREQ_KEYS[name]], dtype=np.float64)
            m = sel & presence_true[:, j].astype(bool) & np.isfinite(true)
            item["frequency_mae_hz"][name] = (
                float(np.mean(np.abs(pred["freq_hz"][m, j] - true[m]))) if m.any() else math.nan
            )
        item["index_mae_rad"] = {}
        for j, name in enumerate(INDEX_NAMES):
            true = np.asarray(raw[f"{name}_mod_index"], dtype=np.float64)
            m = sel & presence_true[:, j + 1].astype(bool) & np.isfinite(true)
            item["index_mae_rad"][name] = (
                float(np.mean(np.abs(pred["index"][m, j] - true[m]))) if m.any() else math.nan
            )
        m = sel & mask_snr
        item["snr_mae_db"] = (
            float(np.mean(np.abs(pred["snr_db"][m] - true_snr[m]))) if m.any() else math.nan
        )
        m = sel & mask_rate_esa
        item["rate_accuracy"] = (
            float(np.mean(pred_cls[m] == true_cls[m])) if m.any() else math.nan
        )
        m = sel & mask_rc
        item["rate_cont_within_10pct"] = (
            float(np.mean(within[m])) if m.any() else math.nan
        )
        m = sel & mask_enc
        item["encoding_accuracy"] = (
            float(np.mean(enc_pred[m] == enc_true[m])) if m.any() else math.nan
        )
        m = sel & mask_std
        item["standard_accuracy"] = (
            float(np.mean(std_pred[m] == std_true[m])) if m.any() else math.nan
        ) if "standard_class" in pred else math.nan
        out["per_case"][case] = item

    # Detail par norme (ESA/ECSS vs Intelsat/COMSAT) ---------------------------
    for std_name, sel_std in (("ESA", is_esa), ("Intelsat", is_intelsat)):
        sel = sel_std & presence_true[:, 0].astype(bool)
        item_std: dict[str, Any] = {"n": int(sel.sum())}
        item_std["presence_correct"] = (
            float(np.mean(all_presence_ok[sel])) if sel.any() else math.nan
        )
        item_std["frequency_mae_hz"] = {}
        for j, name in enumerate(COMPONENTS):
            true = np.asarray(raw[FREQ_KEYS[name]], dtype=np.float64)
            m = sel & presence_true[:, j].astype(bool) & np.isfinite(true)
            item_std["frequency_mae_hz"][name] = (
                float(np.mean(np.abs(pred["freq_hz"][m, j] - true[m])))
                if m.any() else math.nan
            )
        item_std["snr_mae_db"] = (
            float(np.mean(np.abs(pred["snr_db"][sel] - true_snr[sel])))
            if sel.any() else math.nan
        )
        m = sel & mask_rate_esa
        item_std["rate_accuracy"] = (
            float(np.mean(pred_cls[m] == true_cls[m])) if m.any() else math.nan
        )
        m = sel & mask_rc
        item_std["rate_cont_within_10pct"] = (
            float(np.mean(within[m])) if m.any() else math.nan
        )
        item_std["rate_cont_mae_log10"] = (
            float(np.mean(np.abs(np.log10(np.maximum(rc_pred[m], 1e-9)
                                          / np.maximum(true_rate[m], 1e-9)))))
            if m.any() else math.nan
        )
        m = sel & mask_enc
        item_std["encoding_accuracy"] = (
            float(np.mean(enc_pred[m] == enc_true[m])) if m.any() else math.nan
        )
        m = sel & mask_mt
        item_std["minor_tone_accuracy"] = (
            float(np.mean(mt_pred[m] == mt_raw[m])) if m.any() else math.nan
        )
        m = sel & mask_std
        item_std["standard_accuracy"] = (
            float(np.mean(std_pred[m] == std_true[m]))
            if m.any() and "standard_class" in pred else math.nan
        )
        out["per_standard"][std_name] = item_std

    # Detail par tranche de SNR (pour les figures) -----------------------------
    edges = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0 + 1e-6])
    per_snr: list[dict[str, Any]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = mask_snr & (true_snr >= lo) & (true_snr < hi)
        item = {"snr_lo": float(lo), "snr_hi": float(hi), "n": int(sel.sum())}
        item["frequency_mae_hz"] = {}
        for j, name in enumerate(COMPONENTS):
            true = np.asarray(raw[FREQ_KEYS[name]], dtype=np.float64)
            m = sel & presence_true[:, j].astype(bool) & np.isfinite(true)
            item["frequency_mae_hz"][name] = (
                float(np.mean(np.abs(pred["freq_hz"][m, j] - true[m]))) if m.any() else math.nan
            )
        item["index_mae_rad"] = {}
        for j, name in enumerate(INDEX_NAMES):
            true = np.asarray(raw[f"{name}_mod_index"], dtype=np.float64)
            m = sel & presence_true[:, j + 1].astype(bool) & np.isfinite(true)
            item["index_mae_rad"][name] = (
                float(np.mean(np.abs(pred["index"][m, j] - true[m]))) if m.any() else math.nan
            )
        item["snr_mae_db"] = (
            float(np.mean(np.abs(pred["snr_db"][sel] - true_snr[sel]))) if sel.any() else math.nan
        )
        item["presence_correct"] = (
            float(np.mean(all_presence_ok[sel])) if sel.any() else math.nan
        )
        m = sel & mask_enc
        item["encoding_accuracy"] = (
            float(np.mean(enc_pred[m] == enc_true[m])) if m.any() else math.nan
        )
        per_snr.append(item)
    out["per_snr"] = per_snr
    return out


# ---------------------------------------------------------------------------
# Evaluation complete + rapport
# ---------------------------------------------------------------------------
def save_predictions_csv(
    path: str | Path,
    pred: dict[str, np.ndarray],
    raw: dict[str, np.ndarray],
    symbol_rates: tuple[int, ...],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["index", "case"]
    for name in COMPONENTS:
        header += [f"true_present_{name}", f"pred_present_{name}", f"prob_{name}"]
        header += [f"true_freq_{name}_hz", f"pred_freq_{name}_hz", f"err_freq_{name}_hz"]
    for name in ("tm", "major", "minor"):
        header += [f"true_rel_{name}_hz", f"pred_rel_{name}_hz", f"err_rel_{name}_hz"]
    for name in INDEX_NAMES:
        header += [f"true_idx_{name}", f"pred_idx_{name}", f"err_idx_{name}"]
    header += [
        "true_snr_db",
        "pred_snr_db",
        "err_snr_db",
        "true_standard",
        "pred_standard",
        "standard_prob_intelsat",
        "minor_tone_present",
        "true_minor_tone_class",
        "pred_minor_tone_class",
        "minor_tone_class_conf",
        "true_rate",
        "pred_rate",
        "pred_rate_cont_hz",
        "true_encoding",
        "pred_encoding",
        "tm_sp_prob",
    ]

    rate_map = {i: int(r) for i, r in enumerate(symbol_rates)}
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for i in range(len(pred["presence_prob"])):
            row: list[Any] = [i, str(raw["case"][i])]
            for j, name in enumerate(COMPONENTS):
                true = raw[FREQ_KEYS[name]][i]
                est = pred["freq_hz"][i, j]
                row += [
                    int(raw[f"{name}_present"][i]),
                    int(pred["presence_prob"][i, j] >= 0.5),
                    float(pred["presence_prob"][i, j]),
                    float(true) if np.isfinite(true) else "",
                    float(est),
                    float(est - true) if np.isfinite(true) else "",
                ]
            for j, name in enumerate(("tm", "major", "minor")):
                true_rel = raw[REL_FREQ_KEYS[name]][i]
                est_rel = pred["freq_hz"][i, j + 1] - pred["freq_hz"][i, 0]
                row += [
                    float(true_rel) if np.isfinite(true_rel) else "",
                    float(est_rel),
                    float(est_rel - true_rel) if np.isfinite(true_rel) else "",
                ]
            for j, name in enumerate(INDEX_NAMES):
                true = raw[f"{name}_mod_index"][i]
                est = pred["index"][i, j]
                row += [
                    float(true) if np.isfinite(true) else "",
                    float(est),
                    float(est - true) if np.isfinite(true) else "",
                ]
            true_snr = raw["snr_db"][i]
            row += [
                float(true_snr) if np.isfinite(true_snr) else "",
                float(pred["snr_db"][i]),
                float(pred["snr_db"][i] - true_snr) if np.isfinite(true_snr) else "",
            ]
            true_std = str(raw["standard"][i]) if "standard" in raw else "ESA"
            if "standard_class" in pred:
                pred_std = STANDARDS[int(pred["standard_class"][i])]
                prob_int = float(pred["standard_prob"][i][STANDARDS.index("Intelsat")])
            else:
                pred_std = ""
                prob_int = ""
            if "minor_tone_class" in raw:
                mt_true_val = int(raw["minor_tone_class"][i])
                mt_true_txt = (
                    INTELSAT_MINOR_LABELS[mt_true_val]
                    if 0 <= mt_true_val < len(INTELSAT_MINOR_LABELS) else ""
                )
            else:
                mt_true_txt = ""
            if "minor_tone_class" in pred:
                mt_pred_idx = int(pred["minor_tone_class"][i])
                mt_pred_txt = INTELSAT_MINOR_LABELS[mt_pred_idx]
                mt_conf = float(pred["minor_tone_prob"][i][mt_pred_idx])
            else:
                mt_pred_txt = ""
                mt_conf = ""
            true_rate_val = float(raw["tm_symbol_rate"][i])
            pred_rate = int(symbol_rates[int(pred["rate_class"][i])])
            pred_rate_cont = (
                float(pred["rate_hz_cont"][i]) if "rate_hz_cont" in pred else ""
            )
            row += [
                true_std,
                pred_std,
                prob_int,
                int(raw["minor_present"][i]) if "minor_present" in raw else "",
                mt_true_txt,
                mt_pred_txt,
                mt_conf,
                true_rate_val if true_rate_val > 0 else "",
                pred_rate,
                pred_rate_cont,
            ]
            true_enc = (
                str(raw["tm_encoding"][i]) if "tm_encoding" in raw else ""
            )
            if true_enc == "none":
                true_enc = ""
            pred_enc = (
                "SP"
                if int(pred["encoding_class"][i]) == 1
                else "NRZ"
            )
            prob_sp = float(pred["encoding_prob"][i])
            row += [true_enc, pred_enc, prob_sp]
            writer.writerow(row)


def run_evaluation(
    train_data: dict[str, Any],
    test_data: dict[str, Any],
    model_path: str | Path,
    out_dir: str | Path,
    val_frac: float = 0.15,
    seed: int = 0,
    threshold: float = 0.5,
    batch_size: int = 64,
    device: str | None = None,
    make_figures: bool = True,
) -> dict[str, Any]:
    """Evalue le modele sur train/validation/test et ecrit figures + rapport."""
    from tcr_report import (
        plot_error_hist,
        plot_error_vs_snr,
        plot_encoding_confusion,
        plot_frequency_scatter,
        plot_index_scatter,
        plot_minor_tone_confusion,
        plot_presence_confusion,
        plot_rate_confusion,
        plot_rate_continuous,
        plot_snr_scatter,
        plot_spectra_examples,
        plot_standard_confusion,
        plot_training,
        plot_video_spectra_examples,
        write_report,
    )
    from tcr_views import write_test_views
    from tcr_pll_study import write_pll_study

    out = Path(out_dir)
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if make_figures:
        fig_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(model_path)
    model, checkpoint = load_model(model_path, device=device)
    norm = checkpoint["norm"]
    symbol_rates = tuple(checkpoint["symbol_rates"])
    fs_default = float(checkpoint.get("fs", DEFAULT_FS))
    n_fft = int(checkpoint["n_fft"])

    split_path = model_path.parent / "split.json"
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        train_idx = np.asarray(split["train_idx"], dtype=np.int64)
        val_idx = np.asarray(split["val_idx"], dtype=np.int64)
        train_ds = TCRSpectrumDataset(
            train_data, indices=train_idx, norm=norm, symbol_rates=symbol_rates
        )
        val_ds = TCRSpectrumDataset(
            train_data, indices=val_idx, norm=norm, symbol_rates=symbol_rates
        )
    else:
        train_ds, val_ds, norm, train_idx, val_idx = make_datasets(
            train_data, val_frac=val_frac, seed=seed, symbol_rates=symbol_rates
        )

    test_ds = TCRSpectrumDataset(
        test_data, norm=norm, symbol_rates=symbol_rates, fs=fs_default, n_fft=n_fft
    )

    splits = {"train": train_ds, "val": val_ds, "test": test_ds}
    preds: dict[str, dict[str, np.ndarray]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for name, ds in splits.items():
        pred = predict_dataset(model, ds, batch_size=batch_size, device=device)
        preds[name] = pred
        metrics[name] = evaluate_predictions(
            pred, ds.raw_labels, fs=ds.fs_values, symbol_rates=symbol_rates, threshold=threshold
        )

    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    save_predictions_csv(out / "test_predictions.csv", preds["test"], test_ds.raw_labels, symbol_rates)

    history_path = model_path.parent / "history.json"
    history: list[dict[str, float]] = []
    best_epoch = checkpoint.get("epoch", "-")
    best_val_loss = checkpoint.get("val_loss", math.nan)
    train_time_s = math.nan
    device_str = str(next(model.parameters()).device)
    if history_path.exists():
        hist = json.loads(history_path.read_text(encoding="utf-8"))
        history = hist.get("history", [])
        best_epoch = hist.get("best_epoch", best_epoch)
        best_val_loss = hist.get("best_val_loss", best_val_loss)
        train_time_s = hist.get("train_time_s", train_time_s)
        device_str = hist.get("device", device_str)

    config = train_data.get("meta", {}).get("config", {})
    if config.get("fixed_n_avg") is not None:
        n_avg_txt = str(config["fixed_n_avg"])
    else:
        n_avg_txt = "16-256 (aleatoire)"
    train_fs_all = np.asarray(train_data["labels"]["fs_hz"], dtype=np.float64)
    test_fs_all = np.asarray(test_ds.fs_values, dtype=np.float64)
    config_view = {
        "fs": config.get("fs", fs_default),
        "fs_range_hz": config.get("fs_range"),
        "dataset_fs_variable": bool(config.get("fs_range")),
        "train_fs_min_hz": float(train_fs_all.min()) if len(train_fs_all) else fs_default,
        "train_fs_max_hz": float(train_fs_all.max()) if len(train_fs_all) else fs_default,
        "test_fs_min_hz": float(test_fs_all.min()) if len(test_fs_all) else fs_default,
        "test_fs_max_hz": float(test_fs_all.max()) if len(test_fs_all) else fs_default,
        "n_fft": config.get("n_fft", n_fft),
        "n_avg": n_avg_txt,
        "p_noise": config.get("p_noise", "-"),
        "standards": config.get("standards", list(STANDARDS)),
    }

    case_counts = {
        str(k): int(v)
        for k, v in zip(*np.unique(train_data["labels"]["case"], return_counts=True))
    }
    if "standard" in train_data["labels"]:
        standard_counts = {
            str(k): int(v)
            for k, v in zip(
                *np.unique(train_data["labels"]["standard"], return_counts=True)
            )
        }
    else:
        standard_counts = {"ESA": len(train_data["labels"]["case"])}
    mt_counts: dict[str, int] = {}
    if "minor_tone_class" in train_data["labels"]:
        mt_arr = np.asarray(train_data["labels"]["minor_tone_class"], dtype=np.int64)
        for idx_cls, lab in enumerate(INTELSAT_MINOR_LABELS):
            cnt = int(np.sum(mt_arr == idx_cls))
            if cnt:
                mt_counts[str(lab)] = cnt
    dataset_info = {
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_ds),
        "case_counts": case_counts,
        "standard_counts": standard_counts,
        "minor_tone_counts": mt_counts,
        "train_fs_min_hz": config_view["train_fs_min_hz"],
        "train_fs_max_hz": config_view["train_fs_max_hz"],
        "test_fs_min_hz": config_view["test_fs_min_hz"],
        "test_fs_max_hz": config_view["test_fs_max_hz"],
    }
    model_info = {
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "device": device_str,
        "train_time_s": train_time_s,
    }

    write_pll_study(out)
    if make_figures:
        plot_spectra_examples(test_data, fig_dir / "fig_spectra_examples.png")
        if history:
            plot_training(history, fig_dir / "fig_training.png")
        plot_presence_confusion(metrics["test"], fig_dir / "fig_presence_confusion.png")
        plot_frequency_scatter(preds["test"], test_ds.raw_labels, fig_dir)
        plot_index_scatter(preds["test"], test_ds.raw_labels, fig_dir / "fig_index.png")
        plot_snr_scatter(preds["test"], test_ds.raw_labels, fig_dir / "fig_snr.png")
        plot_error_hist(preds["test"], test_ds.raw_labels, fig_dir / "fig_error_hist.png")
        plot_rate_confusion(metrics["test"], fig_dir / "fig_rate_confusion.png")
        plot_rate_continuous(preds["test"], test_ds.raw_labels, fig_dir / "fig_rate_cont.png")
        plot_error_vs_snr(metrics["test"], fig_dir / "fig_error_vs_snr.png")
        plot_encoding_confusion(metrics["test"], fig_dir / "fig_encoding_confusion.png")
        plot_standard_confusion(metrics["test"], fig_dir / "fig_standard_confusion.png")
        plot_minor_tone_confusion(metrics["test"], fig_dir / "fig_minor_tone_confusion.png")
        plot_video_spectra_examples(test_data, fig_dir / "fig_video_examples.png")
        views_info = write_test_views(
            test_ds, preds["test"], out, threshold=threshold
        )
    else:
        views_info = None

    report_path = write_report(
        out, metrics, history, dataset_info, model_info, config_view
    )
    return {
        "metrics": metrics,
        "predictions": preds,
        "report": report_path,
        "metrics_path": out / "metrics.json",
        "views": views_info,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Detecteur TCR par reseau de neurones (etapes 2 et 3)")
    sub = p.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("train", help="entrainer le detecteur")
    pt.add_argument("--data", type=Path, default=Path("data/train"))
    pt.add_argument("--out", type=Path, default=Path("models"))
    pt.add_argument("--epochs", type=int, default=200)
    pt.add_argument("--batch-size", type=int, default=32)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--weight-decay", type=float, default=1e-3)
    pt.add_argument("--patience", type=int, default=60)
    pt.add_argument("--val-frac", type=float, default=0.15)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--device", default="auto")
    pt.add_argument("--local-channels", type=int, default=32)
    pt.add_argument("--global-channels", type=int, default=64)
    pt.add_argument("--hidden", type=int, default=128)
    pt.add_argument("--dropout", type=float, default=0.15)
    pt.add_argument("--sigma-bins", type=float, default=2.0)

    pe = sub.add_parser("evaluate", help="evaluer et produire le rapport")
    pe.add_argument("--train-data", type=Path, default=Path("data/train"))
    pe.add_argument("--test-data", type=Path, default=Path("data/test"))
    pe.add_argument("--model", type=Path, default=Path("models/detector.pt"))
    pe.add_argument("--out", type=Path, default=Path("results"))
    pe.add_argument("--val-frac", type=float, default=0.15)
    pe.add_argument("--seed", type=int, default=0)
    pe.add_argument("--threshold", type=float, default=0.5)
    pe.add_argument("--batch-size", type=int, default=64)
    pe.add_argument("--device", default="auto")
    pe.add_argument("--no-figures", action="store_true")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    device = None if args.device == "auto" else args.device

    if args.command == "train":
        train_data = load_dataset(args.data)
        symbol_rates = tuple(
            train_data["meta"].get("config", {}).get(
                "symbol_rates", (32768, 16384, 8192, 4096, 2048)
            )
        )
        train_ds, val_ds, norm, train_idx, val_idx = make_datasets(
            train_data, val_frac=args.val_frac, seed=args.seed, symbol_rates=symbol_rates
        )
        print(
            f"Entrainement : {len(train_ds)} signaux, validation : {len(val_ds)} signaux, "
            f"{len(train_ds.symbol_rates)} classes de debit"
        )
        result = train_model(
            train_ds,
            val_ds,
            args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            seed=args.seed,
            device=device,
            local_channels=args.local_channels,
            global_channels=args.global_channels,
            hidden=args.hidden,
            dropout=args.dropout,
            sigma_bins=args.sigma_bins,
        )
        (Path(args.out) / "split.json").write_text(
            json.dumps(
                {
                    "train_idx": train_idx.tolist(),
                    "val_idx": val_idx.tolist(),
                    "val_frac": args.val_frac,
                    "seed": args.seed,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Modele sauvegarde : {result['checkpoint']}")
        print(f"Meilleure epoque : {result['best_epoch']}  perte val : {result['best_val_loss']:.4f}")
        return 0

    train_data = load_dataset(args.train_data)
    test_data = load_dataset(args.test_data)
    result = run_evaluation(
        train_data,
        test_data,
        args.model,
        args.out,
        val_frac=args.val_frac,
        seed=args.seed,
        threshold=args.threshold,
        batch_size=args.batch_size,
        device=device,
        make_figures=not args.no_figures,
    )
    met = result["metrics"]["test"]
    print(f"Rapport : {result['report']}")
    print(f"Metriques : {result['metrics_path']}")
    print(
        "Test : presence conjointe {:.3f}, freq MAE TM {:.0f} Hz, majeur {:.0f} Hz, "
        "mineur {:.0f} Hz, SNR MAE {:.2f} dB, codage NRZ/SP acc {:.3f}".format(
            met["joint"]["all_presence_correct"],
            met["frequency"]["tm"]["abs"]["mae"],
            met["frequency"]["major"]["abs"]["mae"],
            met["frequency"]["minor"]["abs"]["mae"],
            met["snr"]["mae"],
            met["encoding"]["accuracy"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

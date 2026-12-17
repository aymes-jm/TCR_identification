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
)

# Ordre des composantes : porteuse, TM, ton majeur, ton mineur.
COMPONENTS = ("carrier", "tm", "major", "minor")
INDEX_RANGES = (TM_INDEX_RANGE, MAJOR_INDEX_RANGE, MINOR_INDEX_RANGE)
INDEX_NAMES = ("tm", "major", "minor")

N_PRESENCE = 4
N_FREQ = 4
N_INDEX = 3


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
    """Spectres + cibles normalisees pour l'entrainement/evaluation."""

    def __init__(
        self,
        dataset: dict[str, Any],
        indices: np.ndarray | None = None,
        norm: dict[str, float] | None = None,
        fs: float | None = None,
        n_fft: int | None = None,
        augment: bool = False,
        symbol_rates: tuple[int, ...] | None = None,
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
                meta.get("config", {}).get("symbol_rates", (32768, 16384, 8192, 4096, 2048))
            )
        self.symbol_rates = tuple(int(r) for r in symbol_rates)
        if indices is None:
            indices = np.arange(len(spectra), dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self.fs_values = fs_all[self.indices].astype(np.float64)
        self.fs = float(np.mean(self.fs_values)) if len(self.fs_values) else fixed_fs

        # Spectre ramene a la reference Fs=1 MHz pour que le plancher de bruit
        # et la hauteur des raies ne dependent pas du Fs de l'acquisition.
        raw = spectra[self.indices]
        fs_sel = self.fs_values.astype(np.float32)
        corr = np.empty_like(raw, dtype=np.float32)
        for start in range(0, len(raw), 512):
            stop = min(len(raw), start + 512)
            corr[start:stop] = corrected_psd_db(raw[start:stop], fs_sel[start:stop, None])

        if norm is None:
            norm = {
                "mean": float(np.mean(corr)),
                "std": float(np.std(corr) + 1e-6),
            }
        self.norm = norm
        x = (corr - norm["mean"]) / norm["std"]
        x = np.clip(x, -8.0, 8.0).astype(np.float32)
        self.x = torch.from_numpy(x)
        self.ramp = torch.linspace(-1.0, 1.0 - 2.0 / self.n_fft, self.n_fft)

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

        rate = col("tm_symbol_rate").astype(np.int64)
        rate_map = {r: i for i, r in enumerate(self.symbol_rates)}
        rate_cls = np.array([rate_map.get(int(r), -1) for r in rate], dtype=np.int64)
        rate_cls = np.where(tm > 0, rate_cls, -1)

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
            "encoding": torch.from_numpy(enc_target),
            "encoding_mask": torch.from_numpy(enc_mask),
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
    ) -> None:
        super().__init__()
        self.n_bins = int(n_bins)
        self.n_rates = int(n_rates)
        self.sigma_bins = float(sigma_bins)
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
        # Biais positionnel par composante : leve l'ambiguite cote positif/negatif
        # des raies symetriques et aide a la localisation absolue.
        self.hm_pos = nn.Parameter(torch.zeros(N_FREQ, n_bins))
        # Statistiques globales du spectre (moyenne, ecart-type, quantiles) :
        # le niveau du plancher de bruit porte l'information de SNR, que les
        # normalisations par echantillon de la branche convolutive attenuent.
        self.quantile_probs = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
        self.n_summary = 2 + len(self.quantile_probs)

        # Branche globale.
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
        self.fc = nn.Sequential(
            nn.Linear(2 * g + self.n_summary, hidden),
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

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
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
            db = x[:, 0, :]
            mean = db.mean(dim=-1, keepdim=True)
            std = db.std(dim=-1, keepdim=True, unbiased=False)
            sorted_db, _ = torch.sort(db, dim=-1)
            n = db.shape[-1]
            idx = torch.tensor(
                [int(round(p * (n - 1))) for p in self.quantile_probs],
                device=db.device,
                dtype=torch.long,
            )
            quantiles = sorted_db[:, idx]
            summary = torch.cat([mean, std, quantiles], dim=1)
        z = self.fc(torch.cat([pooled, summary], dim=1))
        return {
            "presence_logits": self.presence_head(z),
            "hm_logits": hm_logits,
            "index_logits": self.index_head(z),
            "snr_logit": self.snr_head(z).squeeze(-1),
            "rate_logits": self.rate_head(z),
            "encoding_logit": self.encoding_head(z).squeeze(-1),
        }

    # Decodage -----------------------------------------------------------------
    def frequency_from_logits(self, hm_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Retourne (frequences normalisees [B,4], probabilites [B,4,N])."""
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
        return {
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

        total = (
            self.w_presence * loss_presence
            + self.w_heatmap * loss_heatmap
            + self.w_freq * loss_freq
            + self.w_index * loss_index
            + self.w_snr * loss_snr
            + self.w_rate * loss_rate
            + self.w_encoding * loss_encoding
        )
        parts = {
            "presence": float(loss_presence.detach()),
            "heatmap": float(loss_heatmap.detach()),
            "freq": float(loss_freq.detach()),
            "index": float(loss_index.detach()),
            "snr": float(loss_snr.detach()),
            "rate": float(loss_rate.detach()),
            "encoding": float(loss_encoding.detach()),
        }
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


def train_model(
    train_ds: TCRSpectrumDataset,
    val_ds: TCRSpectrumDataset,
    out_dir: str | Path,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    patience: int = 40,
    seed: int = 0,
    device: str | torch.device | None = None,
    verbose: bool = True,
    local_channels: int = 32,
    global_channels: int = 64,
    hidden: int = 128,
    dropout: float = 0.1,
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
    best_val = float("inf")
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
            outputs = model(x)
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
        with torch.no_grad():
            for x, target in val_loader:
                x = x.to(device, non_blocking=True)
                target = {k: v.to(device, non_blocking=True) for k, v in target.items()}
                outputs = model(x)
                loss, parts = criterion(outputs, target, model)
                val_loss += float(loss.detach()) * len(x)
                n_val += len(x)
                for k, v in parts.items():
                    val_parts[k] = val_parts.get(k, 0.0) + v * len(x)
        val_loss /= max(1, n_val)
        for k in val_parts:
            val_parts[k] /= max(1, n_val)

        scheduler.step()
        record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"train_{k}": v for k, v in train_parts.items()},
            **{f"val_{k}": v for k, v in val_parts.items()},
        }
        history.append(record)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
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
                },
                out / "detector.pt",
            )
        else:
            bad_epochs += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs or bad_epochs == 0):
            print(
                f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                f"best {best_val:.4f} @ {best_epoch}  lr {record['lr']:.2e}  "
                f"({time.time() - t_start:.0f}s)",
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
                "best_val_loss": best_val,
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
        json.dumps({"mean": train_ds.norm["mean"], "std": train_ds.norm["std"]}, indent=2)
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
        "best_val_loss": best_val,
        "checkpoint": out / "detector.pt",
        "device": device,
        "train_time_s": elapsed,
    }


def load_model(path: str | Path, device: str | torch.device | None = None) -> tuple[TCRNet, dict[str, Any]]:
    device = resolve_device(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = TCRNet(**checkpoint["model_kwargs"]).to(device)
    has_encoding = "encoding_head.weight" in checkpoint["state_dict"]
    model.load_state_dict(checkpoint["state_dict"], strict=has_encoding)
    checkpoint["has_encoding"] = bool(has_encoding)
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
    keys = (
        "presence_prob",
        "freq_hz",
        "index",
        "snr_db",
        "rate_prob",
        "rate_class",
        "encoding_prob",
        "encoding_class",
    )
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for x, target in loader:
        x = x.to(device, non_blocking=True)
        fs_b = target.get("fs")
        if fs_b is not None:
            fs_b = fs_b.to(device, non_blocking=True)
        out = model(x)
        dec = model.decode(out, fs_b if fs_b is not None else dataset.fs_values)
        for k in keys:
            chunks[k].append(dec[k].detach().cpu().numpy())
    pred = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
    pred["freq_hz"] = pred["freq_hz"].astype(np.float64)
    pred["presence_prob"] = pred["presence_prob"].astype(np.float64)
    pred["index"] = pred["index"].astype(np.float64)
    pred["snr_db"] = pred["snr_db"].astype(np.float64)
    pred["encoding_prob"] = pred["encoding_prob"].astype(np.float64)
    pred["encoding_class"] = pred["encoding_class"].astype(np.int64)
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
        "joint": {},
        "per_case": {},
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

    # Debit symbole ------------------------------------------------------------
    rate_map = {int(r): i for i, r in enumerate(symbol_rates)}
    true_rate = np.asarray(raw["tm_symbol_rate"], dtype=np.int64)
    true_cls = np.array([rate_map.get(int(r), -1) for r in true_rate], dtype=np.int64)
    mask_rate = (presence_true[:, 1].astype(bool)) & (true_cls >= 0)
    pred_cls = pred["rate_class"].astype(np.int64)
    if mask_rate.any():
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(
            true_cls[mask_rate], pred_cls[mask_rate], labels=np.arange(len(symbol_rates))
        )
        per_class = {}
        for i, r in enumerate(symbol_rates):
            m = mask_rate & (true_cls == i)
            per_class[str(int(r))] = {
                "n": int(m.sum()),
                "recall": float(np.mean(pred_cls[m] == i)) if m.any() else math.nan,
            }
        out["rate"] = {
            "n": int(mask_rate.sum()),
            "accuracy": float(np.mean(pred_cls[mask_rate] == true_cls[mask_rate])),
            "confusion": cm.tolist(),
            "labels": [int(r) for r in symbol_rates],
            "per_class": per_class,
        }
    else:
        out["rate"] = {"n": 0, "accuracy": math.nan, "confusion": [], "labels": []}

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
    rate_ok[has_tm] = pred_cls[has_tm] == true_cls[has_tm]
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
        np.mean(all_presence_ok & rate_ok & encoding_ok & freq_ok & index_ok & snr_ok)
    )
    out["joint"]["rate_correct"] = float(np.mean(rate_ok))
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
        m = sel & mask_rate
        item["rate_accuracy"] = (
            float(np.mean(pred_cls[m] == true_cls[m])) if m.any() else math.nan
        )
        m = sel & mask_enc
        item["encoding_accuracy"] = (
            float(np.mean(enc_pred[m] == enc_true[m])) if m.any() else math.nan
        )
        out["per_case"][case] = item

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
        "true_rate",
        "pred_rate",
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
            true_rate = int(raw["tm_symbol_rate"][i])
            pred_rate = int(symbol_rates[int(pred["rate_class"][i])])
            row += [true_rate if true_rate > 0 else "", pred_rate]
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
        plot_presence_confusion,
        plot_rate_confusion,
        plot_snr_scatter,
        plot_spectra_examples,
        plot_training,
        write_report,
    )
    from tcr_views import write_test_views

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
    }

    case_counts = {
        str(k): int(v)
        for k, v in zip(*np.unique(train_data["labels"]["case"], return_counts=True))
    }
    dataset_info = {
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_ds),
        "case_counts": case_counts,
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
        plot_error_vs_snr(metrics["test"], fig_dir / "fig_error_vs_snr.png")
        plot_encoding_confusion(metrics["test"], fig_dir / "fig_encoding_confusion.png")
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
    pt.add_argument("--lr", type=float, default=2e-3)
    pt.add_argument("--weight-decay", type=float, default=1e-4)
    pt.add_argument("--patience", type=int, default=40)
    pt.add_argument("--val-frac", type=float, default=0.15)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--device", default="auto")
    pt.add_argument("--local-channels", type=int, default=32)
    pt.add_argument("--global-channels", type=int, default=64)
    pt.add_argument("--hidden", type=int, default=128)
    pt.add_argument("--dropout", type=float, default=0.1)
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

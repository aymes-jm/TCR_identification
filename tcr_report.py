#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figures et rapport Markdown pour le detecteur TCR."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tcr_nn import COMPONENTS, INDEX_NAMES, FREQ_KEYS, REL_FREQ_KEYS
from tcr_sim import INTELSAT_MINOR_LABELS, INTELSAT_MINOR_TONES_HZ, STANDARD_LABELS, STANDARDS

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 140,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COMPONENT_LABELS = {
    "carrier": "Porteuse",
    "tm": "Telemesure (TM)",
    "major": "Ton majeur",
    "minor": "Ton mineur",
}
INDEX_LABELS = {"tm": "indice TM", "major": "indice majeur", "minor": "indice mineur"}


def _fmt(value: Any, nd: int = 3) -> str:
    if value is None:
        return "-"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(v) or math.isinf(v):
        return "-"
    return f"{v:.{nd}f}"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_spectra_examples(dataset: dict[str, Any], out_path: Path) -> None:
    spectra = dataset["spectra"]
    labels = dataset["labels"]
    cases = np.asarray(labels["case"])
    meta = dataset.get("meta", {})
    fs_all = np.asarray(
        labels.get("fs_hz", np.full(len(spectra), meta.get("fs_hz", 1_000_000.0))),
        dtype=np.float64,
    )
    freqs_nominal = np.asarray(dataset["freqs_hz"], dtype=np.float64)

    order = ["carrier", "tm", "major", "tm+major", "tm+major+minor", "major+minor", "noise"]
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 12.5), sharex=True)
    for ax, case in zip(axes.ravel(), order):
        idx = np.where(cases == case)[0]
        if len(idx) == 0:
            ax.set_visible(False)
            continue
        i = int(idx[0])
        fs_i = float(fs_all[i])
        if fs_i > 0 and abs(fs_i - float(meta.get("fs_hz", fs_i))) > 1e-6:
            freqs_i = np.fft.fftshift(
                np.fft.fftfreq(len(spectra[i]), d=1.0 / fs_i)
            )
        else:
            freqs_i = freqs_nominal
        ax.plot(freqs_i / 1e3, spectra[i], lw=0.75, color="C0")
        if labels["carrier_present"][i]:
            ax.axvline(labels["carrier_offset_hz"][i] / 1e3, color="k", ls="--", lw=1.0, label="porteuse")
        if labels["tm_present"][i]:
            ax.axvline(labels["tm_subcarrier_hz"][i] / 1e3, color="C1", ls=":", lw=1.2, label="TM")
        if labels["major_present"][i]:
            ax.axvline(labels["major_freq_hz"][i] / 1e3, color="C2", ls="-.", lw=1.2, label="majeur")
        if labels["minor_present"][i]:
            ax.axvline(labels["minor_freq_hz"][i] / 1e3, color="C3", ls="--", lw=1.2, label="mineur")
        snr = labels["snr_db"][i]
        snr_txt = "sans signal" if not np.isfinite(snr) else f"SNR={snr:.1f} dB"
        ax.set_title(f"{case}   {snr_txt}   Fs={fs_i/1e3:.0f} kHz")
        ax.set_ylim(-100, -25)
        if case != "noise":
            ax.legend(fontsize=7, loc="upper right", ncol=2)
    axes[3, 1].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Frequence (kHz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Densite spectrale (dB/Hz)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_training(history: list[dict[str, float]], out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="validation")
    axes[0].set_xlabel("Epoque")
    axes[0].set_ylabel("Perte totale")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].set_title("Perte totale")

    keys = ["presence", "heatmap", "freq", "index", "snr", "rate"]
    for k in keys:
        axes[1].plot(epochs, [h.get(f"val_{k}", np.nan) for h in history], label=k)
    axes[1].set_xlabel("Epoque")
    axes[1].set_ylabel("Perte (validation)")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].set_title("Detail des pertes")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_presence_confusion(metrics: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    for ax, name in zip(axes.ravel(), COMPONENTS):
        st = metrics["presence"][name]
        cm = np.asarray(st["confusion"], dtype=int)
        ax.imshow(cm, cmap="Blues", vmin=0)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                    color="white" if v > cm.max() * 0.6 else "black")
        ax.set_xticks([0, 1], ["absent", "present"])
        ax.set_yticks([0, 1], ["absent", "present"])
        ax.set_xlabel("Predit")
        ax.set_ylabel("Reel")
        ax.set_title(
            f"{COMPONENT_LABELS[name]}  acc={st['accuracy']:.3f}  F1={st['f1']:.3f}  AUC={_fmt(st['roc_auc'], 3)}"
        )
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _scatter_freq(
    pred: dict[str, np.ndarray],
    raw: dict[str, np.ndarray],
    names: list[str],
    use_relative: bool,
    out_path: Path,
    ncols: int,
) -> None:
    nrows = int(math.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.0 * nrows), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        true = np.asarray(raw[FREQ_KEYS[name]], dtype=float)
        est = pred["freq_hz"][:, COMPONENTS.index(name)]
        if use_relative:
            true = np.asarray(raw[REL_FREQ_KEYS[name]], dtype=float)
            est = est - pred["freq_hz"][:, 0]
        mask = np.isfinite(true) & (np.asarray(raw[f"{name}_present"], dtype=bool))
        if name != "carrier":
            mask &= np.asarray(raw["carrier_present"], dtype=bool)
        t = true[mask] / 1e3
        e = est[mask] / 1e3
        snr = np.asarray(raw["snr_db"], dtype=float)[mask]
        sc = ax.scatter(t, e, c=snr, s=9, alpha=0.75, cmap="viridis")
        lim = [min(t.min(), e.min()), max(t.max(), e.max())] if len(t) else [0, 1]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel("Vraie frequence (kHz)")
        ax.set_ylabel("Frequence estimee (kHz)")
        mae = np.mean(np.abs(e - t)) * 1e3 if len(t) else math.nan
        ax.set_title(f"{COMPONENT_LABELS[name]}  MAE={mae:.0f} Hz  n={len(t)}")
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(sc, ax=ax, label="SNR (dB)")
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_frequency_scatter(
    pred: dict[str, np.ndarray], raw: dict[str, np.ndarray], out_dir: Path
) -> None:
    _scatter_freq(
        pred, raw, list(COMPONENTS), False, out_dir / "fig_frequency_abs.png", ncols=2
    )
    _scatter_freq(
        pred, raw, ["tm", "major", "minor"], True, out_dir / "fig_frequency_rel.png", ncols=3
    )


def plot_index_scatter(
    pred: dict[str, np.ndarray], raw: dict[str, np.ndarray], out_path: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for j, (ax, name) in enumerate(zip(axes, INDEX_NAMES)):
        true = np.asarray(raw[f"{name}_mod_index"], dtype=float)
        est = pred["index"][:, j]
        mask = np.isfinite(true) & np.asarray(raw[f"{name}_present"], dtype=bool)
        t, e = true[mask], est[mask]
        snr = np.asarray(raw["snr_db"], dtype=float)[mask]
        sc = ax.scatter(t, e, c=snr, s=10, alpha=0.75, cmap="viridis")
        lo, hi = (0.0, 1.6) if name == "tm" else ((0.4, 1.1) if name == "major" else (0.1, 0.7))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Vrai indice (rad)")
        ax.set_ylabel("Indice estime (rad)")
        mae = np.mean(np.abs(e - t)) if len(t) else math.nan
        ax.set_title(f"{INDEX_LABELS[name]}  MAE={mae:.3f} rad  n={len(t)}")
        fig.colorbar(sc, ax=ax, label="SNR (dB)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_snr_scatter(
    pred: dict[str, np.ndarray], raw: dict[str, np.ndarray], out_path: Path
) -> None:
    true = np.asarray(raw["snr_db"], dtype=float)
    mask = np.isfinite(true)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(true[mask], pred["snr_db"][mask], s=12, alpha=0.75, color="C0")
    ax.plot([5, 30], [5, 30], "k--", lw=1)
    ax.set_xlabel("SNR vrai (dB)")
    ax.set_ylabel("SNR estime (dB)")
    mae = np.mean(np.abs(pred["snr_db"][mask] - true[mask]))
    ax.set_title(f"SNR  MAE={mae:.2f} dB  n={int(mask.sum())}")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_error_hist(
    pred: dict[str, np.ndarray], raw: dict[str, np.ndarray], out_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, name in zip(axes.ravel()[:3], ["carrier", "tm", "major"]):
        true = np.asarray(raw[FREQ_KEYS[name]], dtype=float)
        est = pred["freq_hz"][:, COMPONENTS.index(name)]
        mask = np.isfinite(true) & np.asarray(raw[f"{name}_present"], dtype=bool)
        err = (est[mask] - true[mask]) / 1e3
        ax.hist(err, bins=40, color="C0", alpha=0.8)
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("Erreur de frequence (kHz)")
        ax.set_ylabel("Nombre")
        ax.set_title(f"{COMPONENT_LABELS[name]}  MAE={np.mean(np.abs(err))*1e3:.0f} Hz")
    ax = axes.ravel()[3]
    true = np.asarray(raw["minor_freq_hz"], dtype=float)
    est = pred["freq_hz"][:, 3]
    mask = np.isfinite(true) & np.asarray(raw["minor_present"], dtype=bool)
    err = (est[mask] - true[mask]) / 1e3
    ax.hist(err, bins=40, color="C0", alpha=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Erreur de frequence (kHz)")
    ax.set_ylabel("Nombre")
    ax.set_title(f"Ton mineur  MAE={np.mean(np.abs(err))*1e3:.0f} Hz")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_rate_confusion(metrics: dict[str, Any], out_path: Path) -> None:
    rate = metrics.get("rate", {})
    cm = np.asarray(rate.get("confusion", []), dtype=float)
    labels = rate.get("labels", [])
    if cm.size == 0:
        return
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{int(v)}", ha="center", va="center",
                color="white" if v > cm.max() * 0.6 else "black")
    ax.set_xticks(range(len(labels)), [str(x) for x in labels], rotation=30)
    ax.set_yticks(range(len(labels)), [str(x) for x in labels])
    ax.set_xlabel("Debit predit (baud)")
    ax.set_ylabel("Debit reel (baud)")
    ax.set_title(f"Debit TM  accuracy={_fmt(rate.get('accuracy'), 3)}  n={rate.get('n', 0)}")
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_encoding_confusion(metrics: dict[str, Any], out_path: Path) -> None:
    enc = metrics.get("encoding", {})
    cm = np.asarray(enc.get("confusion", []), dtype=float)
    labels = enc.get("labels", [])
    if cm.size == 0:
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    vmax = float(cm.max()) if cm.size else 1.0
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{int(v)}", ha="center", va="center",
                color="white" if vmax > 0 and v > vmax * 0.6 else "black")
    ax.set_xticks(range(len(labels)), [str(x) for x in labels])
    ax.set_yticks(range(len(labels)), [str(x) for x in labels])
    ax.set_xlabel("Codage predit")
    ax.set_ylabel("Codage reel")
    ax.set_title(
        f"Codage TM (NRZ / SP)  accuracy={_fmt(enc.get('accuracy'), 3)}  "
        f"n={enc.get('n', 0)}"
    )
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_error_vs_snr(metrics: dict[str, Any], out_path: Path) -> None:
    per_snr = metrics.get("per_snr", [])
    if not per_snr:
        return
    centers = [(x["snr_lo"] + x["snr_hi"]) / 2 for x in per_snr]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for name in ("carrier", "tm", "major", "minor"):
        vals = [x["frequency_mae_hz"].get(name, math.nan) / 1e3 for x in per_snr]
        axes[0].plot(centers, vals, marker="o", label=COMPONENT_LABELS[name])
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("MAE frequence (kHz)")
    axes[0].set_title("Erreur de frequence vs SNR")
    axes[0].legend(fontsize=8)
    for name in INDEX_NAMES:
        vals = [x["index_mae_rad"].get(name, math.nan) for x in per_snr]
        axes[1].plot(centers, vals, marker="o", label=INDEX_LABELS[name])
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("MAE indice (rad)")
    axes[1].set_title("Erreur d'indice vs SNR")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_standard_confusion(metrics: dict[str, Any], out_path: Path) -> None:
    std = metrics.get("standard", {})
    cm = np.asarray(std.get("confusion", []), dtype=float)
    labels = std.get("labels", [])
    if cm.size == 0:
        return
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    vmax = float(cm.max()) if cm.size else 1.0
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{int(v)}", ha="center", va="center",
                color="white" if vmax > 0 and v > vmax * 0.6 else "black")
    ax.set_xticks(range(len(labels)), [STANDARD_LABELS.get(x, str(x)) for x in labels],
                  rotation=15)
    ax.set_yticks(range(len(labels)), [STANDARD_LABELS.get(x, str(x)) for x in labels])
    ax.set_xlabel("Norme predite")
    ax.set_ylabel("Norme reelle")
    ax.set_title(
        f"Norme (ESA/ECSS vs Intelsat/COMSAT)  accuracy={_fmt(std.get('accuracy'), 3)}  "
        f"n={std.get('n', 0)}"
    )
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_minor_tone_confusion(metrics: dict[str, Any], out_path: Path) -> None:
    mt = metrics.get("minor_tone", {})
    cm = np.asarray(mt.get("confusion", []), dtype=float)
    labels = mt.get("labels", [])
    if cm.size == 0:
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Purples")
    vmax = float(cm.max()) if cm.size else 1.0
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{int(v)}", ha="center", va="center",
                color="white" if vmax > 0 and v > vmax * 0.6 else "black")
    ax.set_xticks(range(len(labels)), [f"{x} Hz" for x in labels])
    ax.set_yticks(range(len(labels)), [f"{x} Hz" for x in labels])
    ax.set_xlabel("Classe predite")
    ax.set_ylabel("Classe reelle")
    ax.set_title(
        f"Ton mineur Intelsat  accuracy={_fmt(mt.get('accuracy'), 3)}  "
        f"n={mt.get('n', 0)}"
    )
    ax.grid(False)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_rate_continuous(
    pred: dict[str, np.ndarray],
    raw: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    if "rate_hz_cont" not in pred:
        return
    true_rate = np.asarray(raw["tm_symbol_rate"], dtype=np.float64)
    tm = np.asarray(raw["tm_present"], dtype=bool)
    mask = tm & np.isfinite(true_rate) & (true_rate > 0)
    if not mask.any():
        return
    std = np.asarray(raw.get("standard", np.full(len(true_rate), "ESA"))).astype(str)
    fs = np.asarray(raw.get("fs_hz", np.ones(len(true_rate))), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for name, color, marker in (("ESA", "C0", "o"), ("Intelsat", "C3", "s")):
        m = mask & (std == name)
        if m.any():
            ax.loglog(true_rate[m], pred["rate_hz_cont"][m], marker, color=color,
                      ms=4, alpha=0.75, label=f"{STANDARD_LABELS.get(name, name)} (n={int(m.sum())})")
    lo = max(300.0, float(np.min(true_rate[mask])) * 0.8)
    hi = min(60_000.0, float(np.max(true_rate[mask])) * 1.25)
    ax.loglog([lo, hi], [lo, hi], "k--", lw=1.0, label="ideale")
    ax.set_xlabel("Debit symbole reel (bauds)")
    ax.set_ylabel("Debit symbole estime continu (bauds)")
    ax.set_title("Debit TM continu : estime vs vrai")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_video_spectra_examples(dataset: dict[str, Any], out_path: Path) -> None:
    video = dataset.get("video_spectra")
    if video is None or "video_freqs_hz" not in dataset:
        return
    freqs = np.asarray(dataset["video_freqs_hz"], dtype=np.float64)
    labels = dataset["labels"]
    cases = np.asarray(labels["case"])
    stds = np.asarray(labels.get("standard", np.full(len(cases), "ESA"))).astype(str)
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.2), sharex=True)
    for ax, std_name in zip(axes, ("ESA", "Intelsat")):
        idx = np.where((cases == "tm+major+minor") & (stds == std_name))[0]
        if len(idx) == 0:
            ax.set_visible(False)
            continue
        i = int(idx[0])
        ax.semilogx(freqs, video[i], lw=0.9, color="C0")
        if labels["tm_present"][i]:
            ax.axvline(float(labels["tm_subcarrier_rel_hz"][i]), color="C1",
                       ls=":", lw=1.2, label="sous-porteuse TM")
        if labels["major_present"][i]:
            ax.axvline(float(labels["major_freq_rel_hz"][i]), color="C2",
                       ls="-.", lw=1.2, label="ton majeur")
        if labels["minor_present"][i]:
            ax.axvline(float(labels["minor_freq_rel_hz"][i]), color="C3",
                       ls="--", lw=1.2, label="ton mineur")
        ax.set_title(f"Spectre video (phase PM demodulee) - {STANDARD_LABELS.get(std_name, std_name)}")
        ax.set_ylabel("Densite spectrale (dB/Hz)")
        ax.legend(fontsize=7, loc="upper left")
    axes[-1].set_xlabel("Frequence video (Hz, echelle log)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def write_report(
    out_dir: Path,
    metrics_by_split: dict[str, dict[str, Any]],
    history: list[dict[str, float]],
    dataset_info: dict[str, Any],
    model_info: dict[str, Any],
    config: dict[str, Any],
) -> Path:
    fig_dir = out_dir / "figures"
    lines: list[str] = []
    lines.append("# Detection et estimation de signaux TCR par reseau de neurones\n")
    lines.append(f"Rapport genere le {datetime.now().strftime('%Y-%m-%d %H:%M')}.\n")

    lines.append("## 1. Objectif et modele de signal\n")
    lines.append(
        "Deux normes de signalisations sont simulees : ESA/ECSS (sous-porteuse TM "
        "65.536 kHz nominal, ton majeur 100 kHz, ton mineur 20 kHz, erreurs de "
        "frequence +/-10 %, debits TM discrets 2048 a 32768 bauds) et "
        "Intelsat/COMSAT (ton majeur exactement 1 MHz/36 = 27.777 kHz, tons mineurs "
        "3968 Hz, 283.45 Hz ou 35.4 Hz, sous-porteuse TM dans 50-80 kHz, debit TM "
        "log-uniforme de 500 bauds a Rs_max). Pour Intelsat, Rs_max est borne pour que "
        "le lobe principal de la modulation (environ +/-Rs en NRZ, +/-2*Rs en SP-L) "
        "ne recouvre pas le ton majeur. La telemetrie est encodee aleatoirement en "
        "NRZ-L, NRZ-M ou SP-L (split-phase / Manchester), avec une probabilite globale "
        "de 50 % pour la classe SP ; le reseau estime le type de codage binaire NRZ "
        "ou SP. Un offset de porteuse dans [-50, +50] kHz, des phases aleatoires et un "
        "SNR dans [5, 30] dB (rapporte a la bande de numerisation) sont tires.\n"
    )
    lines.append(
        "Le detecteur est un CNN 1D a deux branches RF : une branche locale dilatee a "
        "resolution complete qui produit des cartes de chaleur de frequence "
        "(soft-argmax), et une branche globale qui produit les probabilites de "
        "presence, les indices de modulation, le SNR, la norme, le codage TM "
        "(NRZ vs SP / Manchester), le debit discret ESA et le debit continu "
        "(regression log-frequence). Le spectre RF moyen (2048 points) ne resout pas "
        "les tons mineurs Intelsat a 283.45 Hz ni 35.4 Hz (pas de 244-488 Hz a "
        "500 kHz-1 MHz) : un spectre video haute resolution est donc calcule apres "
        "demodulation PM par PLL (grille hybride log/lineaire 2048 points de 10 Hz "
        "a 120 kHz) et "
        "injecte dans une branche video dediee, qui alimente notamment la "
        "classification du ton mineur Intelsat. La grille video est hybride (2048 "
        "points : 1024 points logarithmiques de 10 Hz a 30 kHz pour les tons "
        "mineurs, puis 1024 points lineaires de 30 a 120 kHz, pas d'environ "
        "88 Hz, pour le lobe TM et l'estimation du debit continu).\n"
    )

    lines.append("## 2. Jeux de donnees\n")
    lines.append(
        _table(
            ["Jeu", "Signaux", "Role"],
            [
                ["Entrainement (sous-ensemble du jeu d'entrainement)", dataset_info.get("n_train", "-"), "apprentissage"],
                ["Validation (sous-ensemble du jeu d'entrainement)", dataset_info.get("n_val", "-"), "arret anticipe / suivi"],
                ["Test", dataset_info.get("n_test", "-"), "evaluation independante (nouveaux signaux)"],
            ],
        )
    )
    lines.append("")
    counts = dataset_info.get("case_counts", {})
    if counts:
        lines.append("Repartition des cas (jeu d'entrainement) :\n")
        lines.append(
            _table(
                ["Cas", "Nombre"],
                [[k, v] for k, v in sorted(counts.items())],
            )
        )
        lines.append("")
    std_counts = dataset_info.get("standard_counts", {})
    if std_counts:
        lines.append("Repartition des normes (jeu d'entrainement) :\n")
        lines.append(
            _table(
                ["Norme", "Nombre"],
                [[STANDARD_LABELS.get(k, k), v] for k, v in sorted(std_counts.items())],
            )
        )
        lines.append("")
    mt_counts = dataset_info.get("minor_tone_counts", {})
    if mt_counts:
        lines.append("Repartition des classes de ton mineur Intelsat (jeu d'entrainement) :\n")
        lines.append(
            _table(
                ["Classe (Hz)", "Nombre"],
                [[str(k), v] for k, v in sorted(mt_counts.items())],
            )
        )
        lines.append("")
    if dataset_info.get("train_fs_min_hz") is not None:
        lines.append(
            f"Plage de Fs observee : entrainement {dataset_info['train_fs_min_hz']/1e3:.0f}-"
            f"{dataset_info['train_fs_max_hz']/1e3:.0f} kHz, test "
            f"{dataset_info['test_fs_min_hz']/1e3:.0f}-{dataset_info['test_fs_max_hz']/1e3:.0f} kHz.\n"
        )
    fs_range = config.get("fs_range_hz")
    if config.get("dataset_fs_variable") or fs_range:
        lo = config.get("train_fs_min_hz", fs_range[0] if fs_range else 0.0)
        hi = config.get("train_fs_max_hz", fs_range[1] if fs_range else 0.0)
        fs_txt = (
            f"Fs variable par signal, tire uniformement dans {lo/1e3:.0f}-{hi/1e3:.0f} kHz "
            f"(plage de reference 500-1000 kHz)"
        )
    else:
        fs_txt = f"Fs = {config.get('fs', 0)/1e3:.0f} kHz"
    lines.append(
        f"Parametres : {fs_txt}, FFT = {config.get('n_fft', '-')} points, "
        f"moyenne sur {config.get('n_avg', '16-256')} salves, p(sans signal) = {config.get('p_noise', '-')}.\n"
    )
    if config.get("dataset_fs_variable") or fs_range:
        lines.append(
            "Le spectre en dB/Hz est ramene a la reference Fs = 1 MHz en ajoutant "
            "10*log10(Fs/1 MHz) avant normalisation : le plancher de bruit et la "
            "hauteur des raies ne dependent ainsi plus du Fs, ce qui permet au meme "
            "reseau de traiter toute la plage 500 kHz - 1 MHz. Les frequences sont "
            "normalisees par Fs/2 puis reconverties en Hz avec le Fs de chaque signal.\n"
        )

    lines.append("## 3. Entrainement\n")
    lines.append(
        _table(
            ["Parametre", "Valeur"],
            [
                ["Parametres du reseau", model_info.get("n_params", "-")],
                ["Epoque retenue", model_info.get("best_epoch", "-")],
                ["Perte de validation", _fmt(model_info.get("best_val_loss"), 4)],
                ["Device", model_info.get("device", "-")],
                ["Duree (s)", _fmt(model_info.get("train_time_s"), 1)],
            ],
        )
    )
    lines.append("")
    lines.append(f"![Courbes d'entrainement](figures/fig_training.png)\n")

    lines.append("## 4. Performances de detection\n")
    for split in ("train", "val", "test"):
        met = metrics_by_split.get(split)
        if met is None:
            continue
        lines.append(f"### Jeu {split} (n={met['n']})\n")
        rows = []
        for name in COMPONENTS:
            st = met["presence"][name]
            rows.append(
                [
                    COMPONENT_LABELS[name],
                    _fmt(st["accuracy"], 3),
                    _fmt(st["precision"], 3),
                    _fmt(st["recall"], 3),
                    _fmt(st["f1"], 3),
                    _fmt(st["roc_auc"], 3),
                    f"{st['tp']}/{st['fp']}/{st['fn']}/{st['tn']}",
                ]
            )
        lines.append(
            _table(
                ["Composante", "Exactitude", "Precision", "Rappel", "F1", "AUC", "TP/FP/FN/TN"],
                rows,
            )
        )
        lines.append("")
    lines.append("![Matrices de confusion](figures/fig_presence_confusion.png)\n")

    met = metrics_by_split.get("test")
    if met is not None:
        lines.append("## 5. Erreurs d'estimation\n")
        lines.append("### Synthese des erreurs (entrainement, validation, test)\n")
        rows = []
        for split in ("train", "val", "test"):
            ms = metrics_by_split.get(split)
            if ms is None:
                continue
            rows.append(
                [
                    split,
                    ms["n"],
                    _fmt(ms["joint"]["all_presence_correct"], 3),
                    _fmt(ms["frequency"]["carrier"]["abs"]["mae"], 1),
                    _fmt(ms["frequency"]["tm"]["abs"]["mae"], 1),
                    _fmt(ms["frequency"]["major"]["abs"]["mae"], 1),
                    _fmt(ms["frequency"]["minor"]["abs"]["mae"], 1),
                    _fmt(ms["index"]["tm"]["all"]["mae"], 3),
                    _fmt(ms["index"]["major"]["all"]["mae"], 3),
                    _fmt(ms["index"]["minor"]["all"]["mae"], 3),
                    _fmt(ms["snr"]["mae"], 2),
                    _fmt(ms["rate"].get("accuracy"), 3),
                    _fmt(ms.get("rate_cont", {}).get("within_10pct"), 3),
                ]
            )
        lines.append(
            _table(
                [
                    "Jeu",
                    "n",
                    "Presence",
                    "MAE porteuse (Hz)",
                    "MAE TM (Hz)",
                    "MAE majeur (Hz)",
                    "MAE mineur (Hz)",
                    "MAE indice TM (rad)",
                    "MAE indice majeur (rad)",
                    "MAE indice mineur (rad)",
                    "MAE SNR (dB)",
                    "Exactitude debit ESA",
                    "Debit continu <10 %",
                ],
                rows,
            )
        )
        lines.append("")
        lines.append("### Detail sur le jeu de test\n")
        lines.append("#### Frequences absolues (bande de base)\n")
        rows = []
        for name in COMPONENTS:
            st = met["frequency"][name]["abs"]
            rows.append(
                [
                    COMPONENT_LABELS[name],
                    st["n"],
                    _fmt(st["mae"], 1),
                    _fmt(st["rmse"], 1),
                    _fmt(st["bias"], 1),
                    _fmt(st["std"], 1),
                    _fmt(st["p95_abs"], 1),
                    _fmt(st["max_abs"], 1),
                ]
            )
        lines.append(
            _table(
                ["Composante", "n", "MAE (Hz)", "RMSE (Hz)", "Biais (Hz)", "Ecart-type (Hz)", "P95 (Hz)", "Max (Hz)"],
                rows,
            )
        )
        lines.append("")
        lines.append("### Frequences relatives a la porteuse\n")
        rows = []
        for name in ("tm", "major", "minor"):
            st = met["frequency"][name]["rel"]
            rows.append(
                [
                    COMPONENT_LABELS[name],
                    st["n"],
                    _fmt(st["mae"], 1),
                    _fmt(st["rmse"], 1),
                    _fmt(st["bias"], 1),
                    _fmt(st["std"], 1),
                    _fmt(st["p95_abs"], 1),
                ]
            )
        lines.append(
            _table(
                ["Composante", "n", "MAE (Hz)", "RMSE (Hz)", "Biais (Hz)", "Ecart-type (Hz)", "P95 (Hz)"],
                rows,
            )
        )
        lines.append("")
        lines.append("### Indices de modulation et SNR\n")
        rows = []
        for name in INDEX_NAMES:
            st = met["index"][name]["all"]
            rows.append(
                [
                    INDEX_LABELS[name],
                    st["n"],
                    _fmt(st["mae"], 3),
                    _fmt(st["rmse"], 3),
                    _fmt(st["bias"], 3),
                    _fmt(st["std"], 3),
                ]
            )
        st = met["snr"]
        rows.append(
            ["SNR (dB)", st["n"], _fmt(st["mae"], 2), _fmt(st["rmse"], 2), _fmt(st["bias"], 2), _fmt(st["std"], 2)]
        )
        lines.append(
            _table(
                ["Grandeur", "n", "MAE", "RMSE", "Biais", "Ecart-type"],
                rows,
            )
        )
        lines.append("")
        lines.append("### Debit symbole TM\n")
        rate = met.get("rate", {})
        lines.append(
            f"Classification discrete ESA/ECSS (5 classes) : exactitude "
            f"**{_fmt(rate.get('accuracy'), 3)}** sur n={rate.get('n', 0)} signaux avec TM.\n"
        )
        rc = met.get("rate_cont", {})
        lines.append(
            f"Estimation continue (regression log-frequence, ESA et Intelsat) : "
            f"erreur relative mediane {_fmt(rc.get('relative', {}).get('median_abs'), 3)}, "
            f"MAE log10 {_fmt(rc.get('log10', {}).get('mae'), 3)}, "
            f"taux a moins de 10 % : **{_fmt(rc.get('within_10pct'), 3)}** "
            f"(n={rc.get('n', 0)}).\n"
        )
        rc_rows = []
        for name in ("ESA", "Intelsat"):
            item = rc.get(name, {})
            rc_rows.append(
                [
                    STANDARD_LABELS.get(name, name),
                    item.get("n", 0),
                    _fmt(item.get("mae_log10"), 3),
                    _fmt(item.get("within_10pct"), 3),
                ]
            )
        lines.append(
            _table(
                ["Norme", "n", "MAE log10(Rs)", "Debit continu <10 %"],
                rc_rows,
            )
        )
        lines.append("")
        lines.append("![Matrice de confusion du debit](figures/fig_rate_confusion.png)\n")
        lines.append("![Debit continu](figures/fig_rate_cont.png)\n")

        lines.append("### Norme (ESA/ECSS vs Intelsat/COMSAT)\n")
        std = met.get("standard", {})
        lines.append(
            f"Exactitude : **{_fmt(std.get('accuracy'), 3)}** sur n={std.get('n', 0)} "
            "signaux avec porteuse et au moins un ton majeur ou mineur (la norme "
            "n'est pas identifiable sur une porteuse pure ou une TM seule).\n"
        )
        cm_std = std.get("confusion", [])
        if len(cm_std) == 2:
            lines.append(
                _table(
                    ["Norme reelle \\ predite", "ESA/ECSS", "Intelsat/COMSAT"],
                    [
                        ["ESA/ECSS", cm_std[0][0], cm_std[0][1]],
                        ["Intelsat/COMSAT", cm_std[1][0], cm_std[1][1]],
                    ],
                )
            )
            lines.append("")
        lines.append("![Matrice de confusion de la norme](figures/fig_standard_confusion.png)\n")

        lines.append("### Ton mineur Intelsat (3968 / 283.45 / 35.4 Hz)\n")
        mt = met.get("minor_tone", {})
        lines.append(
            f"Exactitude de la classe : **{_fmt(mt.get('accuracy'), 3)}** sur "
            f"n={mt.get('n', 0)} signaux Intelsat avec ton mineur.\n"
        )
        cm_mt = mt.get("confusion", [])
        if len(cm_mt) == 3:
            labels_mt = [str(x) for x in mt.get("labels", INTELSAT_MINOR_LABELS)]
            lines.append(
                _table(
                    ["Classe reelle \\ predite"] + [f"{x} Hz" for x in labels_mt],
                    [
                        [f"{labels_mt[i]} Hz"] + [cm_mt[i][j] for j in range(3)]
                        for i in range(3)
                    ],
                )
            )
            lines.append("")
        per_mt_rows = []
        for lab in INTELSAT_MINOR_LABELS:
            item = mt.get("per_class", {}).get(str(lab))
            if item is not None:
                per_mt_rows.append(
                    [f"{lab} Hz", item["n"], _fmt(item["recall"], 3)]
                )
        if per_mt_rows:
            lines.append(_table(["Classe", "n", "Rappel"], per_mt_rows))
            lines.append("")
        lines.append("![Matrice de confusion du ton mineur](figures/fig_minor_tone_confusion.png)\n")
        lines.append("![Spectres video ESA et Intelsat](figures/fig_video_examples.png)\n")

        lines.append("### Codage TM (NRZ / SP)\n")
        enc = met.get("encoding", {})
        lines.append(
            f"Exactitude : **{_fmt(enc.get('accuracy'), 3)}**, exactitude equilibree : "
            f"**{_fmt(enc.get('balanced_accuracy'), 3)}**, AUC : "
            f"**{_fmt(enc.get('roc_auc'), 3)}** sur n={enc.get('n', 0)} signaux avec TM.\n"
        )
        cm_enc = enc.get("confusion", [])
        if len(cm_enc) == 2:
            lines.append(
                _table(
                    ["Codage reel \\ predit", "NRZ", "SP"],
                    [
                        ["NRZ", cm_enc[0][0], cm_enc[0][1]],
                        ["SP", cm_enc[1][0], cm_enc[1][1]],
                    ],
                )
            )
            lines.append("")
        code_rows = []
        for code in ("NRZ-L", "NRZ-M", "SP-L"):
            item = enc.get("per_code", {}).get(code)
            if item is not None:
                code_rows.append(
                    [
                        code,
                        item["n"],
                        _fmt(item["accuracy"], 3),
                        _fmt(item["prob_sp_mean"], 3),
                    ]
                )
        if code_rows:
            lines.append(
                _table(
                    ["Codage simule", "n", "Exactitude NRZ/SP", "Prob. SP moyenne"],
                    code_rows,
                )
            )
            lines.append("")
        lines.append(
            "![Matrice de confusion du codage](figures/fig_encoding_confusion.png)\n"
        )

        lines.append("## 6. Metriques conjointes\n")
        joint = met["joint"]
        lines.append(
            _table(
                ["Critere", "Taux de reussite"],
                [
                    ["4 decisions de presence correctes", _fmt(joint["all_presence_correct"], 3)],
                    ["Debit TM correct (si TM presente)", _fmt(joint.get("rate_correct"), 3)],
                    ["Codage TM correct (si TM presente)", _fmt(joint.get("encoding_correct"), 3)],
                    ["Presence + debit TM corrects", _fmt(joint["all_presence_and_rate_correct"], 3)],
                    ["Presence + debit + codage corrects", _fmt(joint.get("all_presence_rate_encoding_correct"), 3)],
                    ["Norme correcte (si porteuse)", _fmt(joint.get("standard_correct"), 3)],
                    ["Classe ton mineur Intelsat correcte", _fmt(joint.get("minor_tone_correct"), 3)],
                    ["Presence + debit + codage + norme corrects", _fmt(joint.get("all_presence_rate_encoding_standard_correct"), 3)],
                    ["Frequences a moins de 1 kHz", _fmt(joint.get("frequency_under_1khz"), 3)],
                    ["Indices a moins de 0.1 rad", _fmt(joint.get("index_under_0p1rad"), 3)],
                    ["SNR a moins de 1 dB", _fmt(joint.get("snr_under_1db"), 3)],
                    [
                        "Succes complet (tous les criteres ci-dessus)",
                        _fmt(joint["full_success"], 3),
                    ],
                ],
            )
        )
        lines.append("")

        lines.append("## 7. Detail par type de signal (test)\n")
        rows = []
        for case, item in sorted(met["per_case"].items()):
            rows.append(
                [
                    case,
                    item["n"],
                    _fmt(item["presence_correct"], 3),
                    _fmt(item["frequency_mae_hz"].get("tm", math.nan), 1),
                    _fmt(item["frequency_mae_hz"].get("major", math.nan), 1),
                    _fmt(item["frequency_mae_hz"].get("minor", math.nan), 1),
                    _fmt(item["index_mae_rad"].get("tm", math.nan), 3),
                    _fmt(item["snr_mae_db"], 2),
                    _fmt(item["rate_accuracy"], 3),
                    _fmt(item.get("rate_cont_within_10pct"), 3),
                    _fmt(item.get("encoding_accuracy"), 3),
                    _fmt(item.get("standard_accuracy"), 3),
                ]
            )
        lines.append(
            _table(
                ["Cas", "n", "Presence", "MAE TM (Hz)", "MAE majeur (Hz)", "MAE mineur (Hz)", "MAE indice TM (rad)", "MAE SNR (dB)", "Debit ESA", "Debit continu", "Codage", "Norme"],
                rows,
            )
        )
        lines.append("")

        lines.append("### Detail par norme (test)\n")
        std_rows = []
        for name, item in met.get("per_standard", {}).items():
            std_rows.append(
                [
                    STANDARD_LABELS.get(name, name),
                    item.get("n", 0),
                    _fmt(item.get("presence_correct"), 3),
                    _fmt(item.get("frequency_mae_hz", {}).get("tm"), 1),
                    _fmt(item.get("frequency_mae_hz", {}).get("major"), 1),
                    _fmt(item.get("frequency_mae_hz", {}).get("minor"), 1),
                    _fmt(item.get("snr_mae_db"), 2),
                    _fmt(item.get("rate_accuracy"), 3),
                    _fmt(item.get("rate_cont_within_10pct"), 3),
                    _fmt(item.get("rate_cont_mae_log10"), 3),
                    _fmt(item.get("encoding_accuracy"), 3),
                    _fmt(item.get("minor_tone_accuracy"), 3),
                ]
            )
        lines.append(
            _table(
                ["Norme", "n", "Presence", "MAE TM (Hz)", "MAE majeur (Hz)", "MAE mineur (Hz)", "MAE SNR (dB)", "Debit ESA", "Debit continu <10 %", "MAE log10(Rs)", "Codage", "Ton mineur"],
                std_rows,
            )
        )
        lines.append("")

        lines.append("## 8. Erreurs en fonction du SNR (test)\n")
        rows = []
        for item in met["per_snr"]:
            rows.append(
                [
                    f"{item['snr_lo']:.0f}-{item['snr_hi']:.0f}",
                    item["n"],
                    _fmt(item["frequency_mae_hz"].get("tm", math.nan), 1),
                    _fmt(item["frequency_mae_hz"].get("major", math.nan), 1),
                    _fmt(item["frequency_mae_hz"].get("minor", math.nan), 1),
                    _fmt(item["index_mae_rad"].get("tm", math.nan), 3),
                    _fmt(item["snr_mae_db"], 2),
                    _fmt(item["presence_correct"], 3),
                    _fmt(item.get("encoding_accuracy"), 3),
                ]
            )
        lines.append(
            _table(
                ["SNR (dB)", "n", "MAE TM (Hz)", "MAE majeur (Hz)", "MAE mineur (Hz)", "MAE indice TM (rad)", "MAE SNR (dB)", "Presence", "Codage"],
                rows,
            )
        )
        lines.append("")

    lines.append("## 9. Reglage de la bande de boucle PLL (2BL)\n")
    try:
        from tcr_pll_study import pll_bandwidth_markdown
        from tcr_pll import PLL_DEFAULT_TWO_BL_HZ, PLL_TWO_BL_CHOICES_HZ

        lines.append(
            "La PLL du second ordre (amortissement zeta = 0.707) utilise la "
            "convention 2*B_L = 2*pi*f_n*(zeta + 1/(4*zeta)), soit 2BL = 6.664*f_n. "
            "Le gain du residu de phase |1 - H(f)| indique si un ton reste present "
            "dans le spectre video : proche de 1 il est intact, proche de 0 il est "
            "absorbe par la boucle. Le tableau ci-dessous etudie les valeurs proposees "
            "2BL = 10, 30, 100, 300, 1000 et 3000 Hz pour les tons mineurs Intelsat "
            "et un residu de porteuse a 10 Hz.\n"
        )
        lines.append(pll_bandwidth_markdown())
        lines.append("")
        lines.append(
            f"Le reglage retenu par defaut est **2BL = {PLL_DEFAULT_TWO_BL_HZ:.0f} Hz** "
            f"(f_n = {PLL_DEFAULT_TWO_BL_HZ/6.664:.2f} Hz) : il conserve le ton mineur "
            "de 35.4 Hz (gain 0.984) ainsi que 283.45 Hz et 3968 Hz, tout en offrant "
            "une poursuite suffisante du reliquat de porteuse (residu a 10 Hz reduit "
            "d'environ 60 %). Les valeurs 300 Hz et plus attenuent deja fortement le ton "
            "35.4 Hz, et 1000-3000 Hz l'absorbent presque completement.\n"
        )
        lines.append("![Etude du reglage 2BL](figures/fig_pll_2bl_study.png)\n")
    except Exception as exc:
        lines.append(f"*(Etude 2BL indisponible : {exc})*\n")

    lines.append("## 10. Figures\n")
    figs = [
        ("fig_spectra_examples.png", "Exemples de spectres simules (un cas par panneau)."),
        ("fig_frequency_abs.png", "Frequences absolues : estimees vs vraies (test)."),
        ("fig_frequency_rel.png", "Frequences relatives a la porteuse : estimees vs vraies (test)."),
        ("fig_index.png", "Indices de modulation : estimes vs vrais (test)."),
        ("fig_snr.png", "SNR : estime vs vrai (test)."),
        ("fig_error_hist.png", "Histogrammes des erreurs de frequence (test)."),
        ("fig_error_vs_snr.png", "Erreurs d'estimation en fonction du SNR (test)."),
        ("fig_encoding_confusion.png", "Matrice de confusion du codage TM NRZ / SP (test)."),
        ("fig_standard_confusion.png", "Matrice de confusion de la norme ESA/ECSS vs Intelsat/COMSAT (test)."),
        ("fig_minor_tone_confusion.png", "Matrice de confusion de la classe de ton mineur Intelsat (test)."),
        ("fig_rate_cont.png", "Debit TM continu estime vs vrai (ESA et Intelsat, test)."),
        ("fig_video_examples.png", "Exemples de spectres video demodules (ESA et Intelsat)."),
        ("fig_pll_2bl_study.png", "Etude du compromis de bande de boucle PLL 2BL."),
    ]
    for fname, caption in figs:
        if (out_dir / "figures" / fname).exists():
            lines.append(f"![{caption}](figures/{fname})\n")
            lines.append(f"*{caption}*\n")

    views_dir = out_dir / "test_views"
    if (views_dir / "index.html").exists():
        n_test_views = (metrics_by_split.get("test") or {}).get("n", 0)
        lines.append("## 11. Vues spectrales par test (entree exacte du reseau)\n")
        lines.append(
            "Pour chaque signal du jeu de test, une figure montre la vue exacte injectee "
            "au reseau : le canal 0 est le spectre en dB/Hz ramene a Fs=1 MHz "
            "(ajout de 10*log10(Fs/1 MHz)), normalise par les statistiques "
            "d'entrainement puis borne a [-8, 8] (`clip((spectre_corrige - moyenne) / "
            "ecart_type, -8, 8)`), et le canal 1 est la rampe frequentielle lineaire "
            "[-1, 1) sur 2048 points. Les traits pleins indiquent les frequences vraies "
            "et les pointilles les frequences estimees ; le panneau inferieur de chaque "
            "figure donne les resultats obtenus sur cette vue (presences, frequences, "
            "indices, SNR, debit).\n"
        )
        lines.append(
            f"- Galerie HTML des {n_test_views} tests : "
            "[test_views/index.html](test_views/index.html)\n"
            "- Figures PNG individuelles : `test_views/test_000.png` a "
            f"`test_views/test_{max(n_test_views - 1, 0):03d}.png`\n"
            "- Tableau par test : [test_views/results.csv](test_views/results.csv)\n"
        )
        lines.append("")

    lines.append("## 12. Limites et discussion\n")
    lines.append(
        "- L'ambiguite cote positif/negatif des raies symetriques d'une modulation PM "
        "est levee par convention (la composante utile est la copie a frequence la plus "
        "haute). Le modele apprend ce biais de position.\n"
        "- Lorsque la raie de porteuse est fortement supprimee (indice TM proche de pi/2), "
        "l'offset de porteuse est moins observable ; l'erreur augmente sur ces cas.\n"
        "- Les signaux sans porteuse sont inclus dans le jeu de donnees (classe bruit) "
        "afin que la sortie 'presence de la porteuse' ait un sens ; ce cas n'est pas "
        "liste explicitement dans la specification mais correspond a une acquisition "
        "sans signal.\n"
        "- Le spectre RF 2048 points a une resolution de 244-488 Hz (Fs=500 kHz-1 MHz) : "
        "il ne peut pas separer 283.45 Hz et 35.4 Hz. Ces tons Intelsat sont donc "
        "classes a partir du spectre video hybride log/lineaire (resolution 15-30 Hz "
        "selon la duree), apres PLL et demodulation PM. Le plancher du spectre video "
        "depend de la bande de boucle 2BL ; le reglage recommande est 2BL = 100 Hz, "
        "qui preserve les tons jusqu'a 35.4 Hz tout en suivant le reliquat de "
        "porteuse. Le debit continu Intelsat est log-uniforme de 500 bauds a Rs_max : "
        "a 500 bauds, le lobe TM ne couvre que quelques canaux de la FFT 2048 points, "
        "ce qui explique un taux a moins de 10 % plus faible cote Intelsat qu'en "
        "ESA/ECSS.\n"
    )
    met_test = metrics_by_split.get("test")
    if met_test is not None:
        n_test = int(met_test["n"])
        n_pres_err = int(
            sum(st["fp"] + st["fn"] for st in met_test["presence"].values())
        )
        joint = met_test["joint"]
        rate = met_test.get("rate", {})
        rc_test = met_test.get("rate_cont", {})
        lines.append(
            f"- Sur le jeu de test ({n_test} signaux, {4 * n_test} decisions de presence), "
            f"{n_pres_err} decision(s) de presence sont erronees ; le debit discret ESA "
            f"est correct dans {_fmt(rate.get('accuracy'), 3)} des cas ESA avec TM "
            f"(n={rate.get('n', 0)}), le debit continu est a moins de 10 % dans "
            f"{_fmt(rc_test.get('within_10pct'), 3)} des cas avec TM "
            f"(n={rc_test.get('n', 0)}) et le codage NRZ/SP dans "
            f"{_fmt(met_test.get('encoding', {}).get('accuracy'), 3)} des cas.\n"
        )
        lines.append(
            f"- Le taux de succes complet sur le test est {_fmt(joint.get('full_success'), 3)} ; "
            f"les taux de respect des criteres individuels sont : SNR < 1 dB "
            f"{_fmt(joint.get('snr_under_1db'), 3)}, indices < 0.1 rad "
            f"{_fmt(joint.get('index_under_0p1rad'), 3)}, frequences < 1 kHz "
            f"{_fmt(joint.get('frequency_under_1khz'), 3)}.\n"
        )
        lines.append(
            f"- Sur le test, le SNR est estime avec une MAE de {_fmt(met_test['snr'].get('mae'), 2)} dB "
            "grace aux statistiques de niveau spectral ajoutees a la branche globale ; "
            "l'erreur de frequence TM depend du SNR (voir section 8).\n"
        )
    n_total_train = int(dataset_info.get("n_train", 0)) + int(dataset_info.get("n_val", 0))
    lines.append(
        f"- Avec {n_total_train} signaux simules d'entrainement pour 14 sorties, il s'agit "
        "d'une preuve de concept ; une validation sur acquisitions reelles ou des "
        "simulations plus variees reste necessaire.\n"
    )

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path

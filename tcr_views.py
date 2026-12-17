#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vues spectrales par test : exactement ce qui est injecte au reseau + resultats.

Pour chaque signal du jeu de test, produit une figure PNG et une entree HTML :
  - canal 0 : spectre normalise (z-score) et borne [-8, 8] via la normalisation
    d'entrainement (c'est le tenseur exact vu par la premiere convolution) ;
  - canal 1 : rampe frequentielle lineaire [-1, 1) (rappel dans le titre) ;
  - marqueurs des frequences vraies (traits pleins) et estimees (pointilles) ;
  - encadre des resultats obtenus sur cette vue : presences, frequences,
    indices de modulation, SNR, debit symbole et codage TM (NRZ / SP).
"""

from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tcr_nn import (
    COMPONENTS,
    FREQ_KEYS,
    INDEX_NAMES,
    REL_FREQ_KEYS,
    TCRSpectrumDataset,
)
from tcr_sim import INTELSAT_MINOR_LABELS, STANDARD_LABELS, STANDARDS

COMPONENT_LABELS = {
    "carrier": "Porteuse",
    "tm": "Telemetrie",
    "major": "Ton majeur",
    "minor": "Ton mineur",
}
INDEX_LABELS = {"tm": "indice TM", "major": "indice majeur", "minor": "indice mineur"}
COLORS = {
    "carrier": "#000000",
    "tm": "#d95f02",
    "major": "#1b9e77",
    "minor": "#7570b3",
}


def _finite(v: Any) -> bool:
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def _fmt(v: Any, fmt: str = ".3f", unit: str = "") -> str:
    return f"{float(v):{fmt}}{unit}" if _finite(v) else "-"


def _fmt_hz(err_hz: Any) -> str:
    if not _finite(err_hz):
        return "-"
    v = float(err_hz)
    if abs(v) >= 1000.0:
        return f"{v / 1e3:+.3f} kHz"
    return f"{v:+.0f} Hz"


def _fmt_khz(v_hz: Any) -> str:
    return f"{float(v_hz) / 1e3:.3f} kHz" if _finite(v_hz) else "-"


def _presence_line(
    name: str,
    truth: bool,
    pred_bool: bool,
    prob: float,
) -> str:
    etat = "OK" if truth == pred_bool else "ERREUR"
    return (
        f"  {COMPONENT_LABELS[name]:<11}: reel={'OUI' if truth else 'NON':<3} "
        f"estime={'OUI' if pred_bool else 'NON':<3} p={prob:.3f}  [{etat}]"
    )


def _build_result_text(
    i: int,
    raw: dict[str, np.ndarray],
    pred: dict[str, np.ndarray],
    symbol_rates: tuple[int, ...],
    threshold: float,
) -> tuple[str, list[str]]:
    """Retourne le texte affiche sur la figure et les lignes de synthese."""
    p_probs = pred["presence_prob"][i]
    pred_bool = [bool(p_probs[j] >= threshold) for j in range(4)]
    lines = ["RESULTATS SUR CETTE VUE (canal 0 + rampe canal 1)"]
    true_std = str(raw["standard"][i]) if "standard" in raw else "ESA"
    if "standard_class" in pred:
        pred_std = STANDARDS[int(pred["standard_class"][i])]
        etat_std = "OK" if pred_std == true_std else "ERREUR"
        lines.append(
            f"Norme            : vraie {STANDARD_LABELS.get(true_std, true_std)} | "
            f"est. {STANDARD_LABELS.get(pred_std, pred_std)} ({etat_std})"
        )
    lines.append("Presences :")
    for j, name in enumerate(COMPONENTS):
        truth = bool(raw[f"{name}_present"][i])
        lines.append(
            _presence_line(name, truth, pred_bool[j], float(p_probs[j]))
        )

    lines.append("Frequences (bande de base) :")
    for j, name in enumerate(COMPONENTS):
        true_hz = raw[FREQ_KEYS[name]][i]
        est_hz = pred["freq_hz"][i, j]
        if _finite(true_hz):
            err = float(est_hz) - float(true_hz)
            extra = ""
            if name in REL_FREQ_KEYS:
                true_rel = raw[REL_FREQ_KEYS[name]][i]
                if _finite(true_rel):
                    est_rel = float(est_hz) - float(pred["freq_hz"][i, 0])
                    extra = f" (rel. {_fmt_hz(est_rel - float(true_rel))})"
            lines.append(
                f"  {COMPONENT_LABELS[name]:<11}: vraie {_fmt_khz(true_hz):>12} | "
                f"est. {_fmt_khz(est_hz):>12} | err {_fmt_hz(err):>10}{extra}"
            )
        elif pred_bool[j]:
            lines.append(
                f"  {COMPONENT_LABELS[name]:<11}: absente | "
                f"est. {_fmt_khz(est_hz):>12} | FAUSSE DETECTION"
            )
        else:
            lines.append(
                f"  {COMPONENT_LABELS[name]:<11}: absente | est. {_fmt_khz(est_hz):>12} | OK"
            )

    lines.append("Indices de modulation :")
    for j, name in enumerate(INDEX_NAMES):
        true_idx = raw[f"{name}_mod_index"][i]
        est_idx = pred["index"][i, j]
        if _finite(true_idx):
            err = float(est_idx) - float(true_idx)
            lines.append(
                f"  {INDEX_LABELS[name]:<16}: vrai {float(true_idx):.3f} | "
                f"est. {float(est_idx):.3f} | err {err:+.3f} rad"
            )
        else:
            lines.append(
                f"  {INDEX_LABELS[name]:<16}: absent | est. {float(est_idx):.3f} (non evalue)"
            )

    true_snr = raw["snr_db"][i]
    est_snr = float(pred["snr_db"][i])
    if _finite(true_snr):
        lines.append(
            f"SNR              : vrai {float(true_snr):.2f} dB | est. {est_snr:.2f} dB | "
            f"err {est_snr - float(true_snr):+.2f} dB"
        )
    else:
        lines.append(f"SNR              : non evalue (sans signal) | est. {est_snr:.2f} dB")

    true_rate = float(raw["tm_symbol_rate"][i])
    pred_rate = int(symbol_rates[int(pred["rate_class"][i])])
    pred_rate_cont = (
        float(pred["rate_hz_cont"][i]) if "rate_hz_cont" in pred else float(pred_rate)
    )
    if true_rate > 0:
        if true_std == "Intelsat":
            rel = abs(pred_rate_cont - true_rate) / max(true_rate, 1e-9)
            etat = "OK" if rel <= 0.10 else "ERREUR"
            lines.append(
                f"Debit TM         : vrai {true_rate:.1f} bauds | "
                f"est. continu {pred_rate_cont:.1f} bauds "
                f"(err {100.0 * (pred_rate_cont - true_rate) / true_rate:+.1f} %) [{etat}]"
            )
        else:
            true_int = int(round(true_rate))
            etat = "OK" if true_int == pred_rate else "ERREUR"
            lines.append(
                f"Debit TM         : vrai {true_int} bauds | est. {pred_rate} bauds [{etat}] "
                f"(continu {pred_rate_cont:.0f})"
            )
        true_code = str(raw["tm_encoding"][i]) if "tm_encoding" in raw else ""
        if true_code == "none":
            true_code = ""
        true_cls = "SP" if true_code == "SP-L" else ("NRZ" if true_code else "")
        if "encoding_class" in pred:
            pred_cls = "SP" if int(pred["encoding_class"][i]) == 1 else "NRZ"
            prob_sp = float(pred["encoding_prob"][i])
            etat_enc = "OK" if true_cls == pred_cls else "ERREUR"
            lines.append(
                f"Codage TM        : vrai {true_code or '-'} ({true_cls or '-'}) | "
                f"est. {pred_cls} (p_SP={prob_sp:.3f}) [{etat_enc}]"
            )
        else:
            lines.append(f"Codage TM        : vrai {true_code or '-'} | est. non disponible")
    else:
        lines.append("Debit TM         : sans objet (TM absente)")
        lines.append("Codage TM        : sans objet (TM absente)")

    if "minor_tone_class" in raw and "minor_tone_class" in pred:
        mt_true = int(raw["minor_tone_class"][i])
        if 0 <= mt_true < len(INTELSAT_MINOR_LABELS):
            mt_pred = int(pred["minor_tone_class"][i])
            etat_mt = "OK" if mt_pred == mt_true else "ERREUR"
            lines.append(
                f"Classe mineure   : vraie {INTELSAT_MINOR_LABELS[mt_true]} Hz | "
                f"est. {INTELSAT_MINOR_LABELS[mt_pred]} Hz [{etat_mt}]"
            )

    return "\n".join(lines), lines


def _render_one(
    i: int,
    test_ds: TCRSpectrumDataset,
    pred: dict[str, np.ndarray],
    symbol_rates: tuple[int, ...],
    threshold: float,
    out_png: Path,
) -> dict[str, Any]:
    raw = test_ds.raw_labels
    x0 = test_ds.x[i].detach().cpu().numpy()
    x0_clipped = np.clip(x0, -8.0, 8.0)
    case = str(raw["case"][i])
    n_fft = test_ds.n_fft
    fs = float(test_ds.fs_values[i])
    norm = test_ds.norm
    n_sat = int(np.sum((x0_clipped <= -8.0) | (x0_clipped >= 8.0)))
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs))

    fig = plt.figure(figsize=(13.4, 9.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax.plot(freqs / 1e3, x0_clipped, color="#1f4e79", lw=0.8)

    for j, name in enumerate(COMPONENTS):
        true_present = bool(raw[f"{name}_present"][i])
        pred_present = bool(pred["presence_prob"][i, j] >= threshold)
        true_hz = raw[FREQ_KEYS[name]][i]
        est_hz = float(pred["freq_hz"][i, j])
        color = COLORS[name]
        if true_present and _finite(true_hz):
            ax.axvline(
                float(true_hz) / 1e3,
                color=color,
                ls="-",
                lw=1.2,
                alpha=0.55,
                label=f"vrai {COMPONENT_LABELS[name]}",
            )
        if pred_present:
            ax.axvline(
                est_hz / 1e3,
                color=color,
                ls="--",
                lw=1.35,
                label=f"est. {COMPONENT_LABELS[name]}",
            )

    ax.set_xlim(-fs / 2e3, fs / 2e3)
    ax.set_ylim(-8.6, 8.6)
    ax.set_xlabel("Frequence en bande de base (kHz)")
    ax.set_ylabel("Canal 0 injecte (z-score borne [-8, 8])")
    ax.grid(alpha=0.25)
    ax.set_title(
        f"Test #{i:03d} - cas: {case} - vue exacte du spectre injectee au reseau",
        fontsize=11.5,
        pad=25,
    )
    info = (
        f"canal 0 = clip((spectre_dB corrige Fs=1MHz - {norm['mean']:.2f}) / {norm['std']:.2f}, -8, 8)  |  "
        f"canal 1 = rampe lineaire [-1, 1) sur {n_fft} points  |  "
        f"bins satures: {n_sat}  |  Fs={fs:.0f} Hz"
    )
    ax.text(
        0.5,
        1.012,
        info,
        transform=ax.transAxes,
        va="bottom",
        ha="center",
        fontsize=7.6,
        color="#333333",
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.3, ncol=4, loc="upper right", framealpha=0.92)

    text, _ = _build_result_text(i, raw, pred, symbol_rates, threshold)
    ax_txt = fig.add_subplot(gs[1])
    ax_txt.axis("off")
    ax_txt.text(
        0.0,
        1.0,
        text,
        transform=ax_txt.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=9.0,
        linespacing=1.45,
    )
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    rec: dict[str, Any] = {
        "index": i,
        "case": case,
        "fs_hz": float(fs),
        "image": out_png.name,
        "presence_prob_carrier": float(pred["presence_prob"][i, 0]),
        "presence_prob_tm": float(pred["presence_prob"][i, 1]),
        "presence_prob_major": float(pred["presence_prob"][i, 2]),
        "presence_prob_minor": float(pred["presence_prob"][i, 3]),
        "snr_true_db": float(raw["snr_db"][i]) if _finite(raw["snr_db"][i]) else "",
        "snr_pred_db": float(pred["snr_db"][i]),
        "standard_true": str(raw["standard"][i]) if "standard" in raw else "ESA",
        "standard_pred": (
            STANDARDS[int(pred["standard_class"][i])]
            if "standard_class" in pred else ""
        ),
        "rate_true_baud": float(raw["tm_symbol_rate"][i])
        if float(raw["tm_symbol_rate"][i]) > 0
        else "",
        "rate_pred_baud": int(symbol_rates[int(pred["rate_class"][i])]),
        "rate_pred_cont_baud": (
            float(pred["rate_hz_cont"][i]) if "rate_hz_cont" in pred else ""
        ),
        "minor_tone_true": (
            INTELSAT_MINOR_LABELS[int(raw["minor_tone_class"][i])]
            if "minor_tone_class" in raw and int(raw["minor_tone_class"][i]) >= 0
            else ""
        ),
        "minor_tone_pred": (
            INTELSAT_MINOR_LABELS[int(pred["minor_tone_class"][i])]
            if "minor_tone_class" in pred else ""
        ),
        "encoding_true": (
            str(raw["tm_encoding"][i])
            if "tm_encoding" in raw and str(raw["tm_encoding"][i]) != "none"
            else ""
        ),
        "encoding_pred": (
            "SP" if int(pred["encoding_class"][i]) == 1 else "NRZ"
        )
        if "encoding_class" in pred
        else "",
        "encoding_sp_prob": (
            float(pred["encoding_prob"][i]) if "encoding_prob" in pred else ""
        ),
    }
    for j, name in enumerate(COMPONENTS):
        rec[f"present_true_{name}"] = int(bool(raw[f"{name}_present"][i]))
        rec[f"present_pred_{name}"] = int(
            bool(pred["presence_prob"][i, j] >= threshold)
        )
        true_hz = raw[FREQ_KEYS[name]][i]
        est_hz = float(pred["freq_hz"][i, j])
        rec[f"freq_true_hz_{name}"] = float(true_hz) if _finite(true_hz) else ""
        rec[f"freq_pred_hz_{name}"] = est_hz
        rec[f"freq_err_hz_{name}"] = (
            est_hz - float(true_hz) if _finite(true_hz) else ""
        )
        if name in REL_FREQ_KEYS:
            true_rel = raw[REL_FREQ_KEYS[name]][i]
            est_rel = est_hz - float(pred["freq_hz"][i, 0])
            rec[f"freq_true_rel_hz_{name}"] = (
                float(true_rel) if _finite(true_rel) else ""
            )
            rec[f"freq_pred_rel_hz_{name}"] = est_rel
            rec[f"freq_err_rel_hz_{name}"] = (
                est_rel - float(true_rel) if _finite(true_rel) else ""
            )
    for j, name in enumerate(INDEX_NAMES):
        true_idx = raw[f"{name}_mod_index"][i]
        est_idx = float(pred["index"][i, j])
        rec[f"idx_true_{name}"] = float(true_idx) if _finite(true_idx) else ""
        rec[f"idx_pred_{name}"] = est_idx
        rec[f"idx_err_{name}"] = (
            est_idx - float(true_idx) if _finite(true_idx) else ""
        )
    return rec


def _html_table(rec: dict[str, Any]) -> str:
    def yn(v: Any) -> str:
        return "OUI" if int(v) else "NON"

    def badge(present: int, pred: int) -> str:
        ok = int(present) == int(pred)
        return (
            f"<span class='ok'>OK</span>" if ok else f"<span class='ko'>ERREUR</span>"
        )

    rows: list[str] = []
    lines_tr: list[str] = []
    for name in COMPONENTS:
        tr = int(rec[f"present_true_{name}"])
        pr = int(rec[f"present_pred_{name}"])
        prob = float(rec[f"presence_prob_{name}"])
        lbl = COMPONENT_LABELS[name]
        lines_tr.append(
            f"<tr><td>{lbl}</td><td>{yn(tr)}</td><td>{yn(pr)} "
            f"(p={prob:.3f})</td><td>{badge(tr, pr)}</td></tr>"
        )
    rows.append(
        "<table class='mini'><thead><tr><th>Composante</th><th>Reel</th>"
        "<th>Estime</th><th>Presence</th></tr></thead><tbody>"
        + "".join(lines_tr)
        + "</tbody></table>"
    )

    lines_fr: list[str] = []
    for name in COMPONENTS:
        true_hz = rec[f"freq_true_hz_{name}"]
        est_hz = rec[f"freq_pred_hz_{name}"]
        err_hz = rec[f"freq_err_hz_{name}"]
        rel = (
            f" / rel. {_fmt_hz(rec.get(f'freq_err_rel_hz_{name}'))}"
            if f"freq_err_rel_hz_{name}" in rec
            else ""
        )
        lines_fr.append(
            f"<tr><td>{COMPONENT_LABELS[name]}</td>"
            f"<td>{_fmt_khz(true_hz)}</td><td>{_fmt_khz(est_hz)}</td>"
            f"<td>{_fmt_hz(err_hz)}{rel}</td></tr>"
        )
    rows.append(
        "<table class='mini'><thead><tr><th>Frequence</th><th>Vraie</th>"
        "<th>Estimee</th><th>Erreur</th></tr></thead><tbody>"
        + "".join(lines_fr)
        + "</tbody></table>"
    )

    lines_idx: list[str] = []
    for name in INDEX_NAMES:
        true_idx = rec[f"idx_true_{name}"]
        lines_idx.append(
            f"<tr><td>{INDEX_LABELS[name]}</td>"
            f"<td>{_fmt(true_idx, '.3f')}</td>"
            f"<td>{float(rec[f'idx_pred_{name}']):.3f}</td>"
            f"<td>{_fmt(rec[f'idx_err_{name}'], '+.3f')}</td></tr>"
        )
    rows.append(
        "<table class='mini'><thead><tr><th>Indice</th><th>Vrai (rad)</th>"
        "<th>Estime (rad)</th><th>Erreur (rad)</th></tr></thead><tbody>"
        + "".join(lines_idx)
        + "</tbody></table>"
    )

    true_rate = rec["rate_true_baud"]
    pred_rate = rec["rate_pred_baud"]
    true_std = str(rec.get("standard_true", "ESA") or "ESA")
    pred_std = str(rec.get("standard_pred", "") or "")
    std_ok = (not pred_std) or (pred_std == true_std)
    pred_cont = rec.get("rate_pred_cont_baud", "")
    if true_rate == "":
        rate_ok = True
        rate_txt = "sans objet"
    elif true_std == "Intelsat" and _finite(pred_cont):
        rel = abs(float(pred_cont) - float(true_rate)) / max(float(true_rate), 1e-9)
        rate_ok = rel <= 0.10
        rate_txt = f"{float(pred_cont):.1f} ba (err {100.0 * (float(pred_cont) - float(true_rate)) / float(true_rate):+.1f} %)"
    else:
        rate_ok = int(round(float(true_rate))) == int(pred_rate)
        rate_txt = f"{pred_rate} ba"
    rows.append(
        "<table class='mini'><thead><tr><th>Norme vraie</th><th>Norme estimee</th>"
        "<th>SNR vrai</th><th>SNR estime</th><th>Debit vrai</th><th>Debit estime</th>"
        "</tr></thead>"
        f"<tbody><tr><td>{STANDARD_LABELS.get(true_std, true_std)}</td>"
        f"<td>{STANDARD_LABELS.get(pred_std, pred_std) if pred_std else '-'} "
        + ("<span class='ok'>OK</span>" if std_ok else "<span class='ko'>ERREUR</span>")
        + f"</td><td>{_fmt(rec['snr_true_db'], '.2f', ' dB')}</td>"
        f"<td>{_fmt(rec['snr_pred_db'], '.2f', ' dB')}</td>"
        f"<td>{f'{float(true_rate):.1f} ba' if true_rate != '' else 'sans objet'}</td>"
        f"<td>{rate_txt} "
        + ("<span class='ok'>OK</span>" if rate_ok else "<span class='ko'>ERREUR</span>")
        + "</td></tr></tbody></table>"
    )
    mt_true = rec.get("minor_tone_true", "")
    mt_pred = rec.get("minor_tone_pred", "")
    if mt_true or mt_pred:
        mt_ok = (not mt_true) or (mt_true == mt_pred)
        mt_state = (
            "<span class='ok'>OK</span>"
            if mt_ok
            else "<span class='ko'>ERREUR</span>"
        )
        rows.append(
            "<table class='mini'><thead><tr><th>Classe ton mineur vraie</th>"
            "<th>Classe predite</th><th>Statut</th></tr></thead>"
            f"<tbody><tr><td>{html.escape(str(mt_true or '-'))} Hz</td>"
            f"<td>{html.escape(str(mt_pred or '-'))} Hz</td>"
            f"<td>{mt_state}</td>"
            "</tr></tbody></table>"
        )
    true_enc = str(rec.get("encoding_true", "") or "")
    pred_enc = str(rec.get("encoding_pred", "") or "")
    enc_src = rec.get("encoding_sp_prob", "")
    if true_enc:
        true_cls = "SP" if true_enc == "SP-L" else "NRZ"
        if pred_enc:
            enc_ok = true_cls == pred_enc
            enc_state = (
                "<span class='ok'>OK</span>"
                if enc_ok
                else "<span class='ko'>ERREUR</span>"
            )
            pred_txt = f"{pred_enc} (SP/Manchester)" if pred_enc == "SP" else pred_enc
            if _finite(enc_src):
                pred_txt += f" (p_SP={float(enc_src):.3f})"
        else:
            enc_state = "-"
            pred_txt = "non disponible"
        rows.append(
            "<table class='mini'><thead><tr><th>Codage TM reel</th>"
            "<th>Classe reelle</th><th>Codage predit</th><th>Statut</th>"
            "</tr></thead>"
            f"<tbody><tr><td>{html.escape(true_enc)}</td>"
            f"<td>{true_cls}</td><td>{html.escape(pred_txt)}</td>"
            f"<td>{enc_state}</td></tr></tbody></table>"
        )
    else:
        rows.append(
            "<table class='mini'><thead><tr><th>Codage TM</th></tr></thead>"
            "<tbody><tr><td>sans objet (TM absente)</td></tr></tbody></table>"
        )
    return "".join(rows)


def write_test_views(
    test_ds: TCRSpectrumDataset,
    pred: dict[str, np.ndarray],
    out_dir: str | Path,
    threshold: float = 0.5,
    make_index: bool = True,
) -> dict[str, Any]:
    """Genere les PNG + CSV + galerie HTML des vues reseau pour chaque test."""
    out_root = Path(out_dir)
    view_dir = out_root / "test_views"
    view_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for i in range(len(test_ds)):
        png = view_dir / f"test_{i:03d}.png"
        records.append(
            _render_one(
                i,
                test_ds,
                pred,
                test_ds.symbol_rates,
                threshold,
                png,
            )
        )

    csv_path = view_dir / "results.csv"
    if records:
        fieldnames = list(records[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
    else:
        csv_path.write_text("", encoding="utf-8")

    summary = {
        "n": len(records),
        "threshold": float(threshold),
        "view_dir": str(view_dir),
        "results_csv": str(csv_path),
        "index_html": str(view_dir / "index.html"),
    }

    if make_index:
        norm = test_ds.norm
        nav = " ".join(
            f"<a href='#test-{i:03d}'>{i:03d}</a>" for i in range(len(records))
        )
        cards: list[str] = []
        for rec in records:
            i = int(rec["index"])
            case = html.escape(str(rec["case"]))
            cards.append(
                f"""
<section class="card" id="test-{i:03d}">
  <h2>Test {i:03d} <span class="case">cas : {case}</span></h2>
  <a href="test_{i:03d}.png"><img src="test_{i:03d}.png" alt="Vue spectrale du test {i:03d}" loading="lazy"></a>
  {_html_table(rec)}
  <p class="links"><a href="test_{i:03d}.png">Ouvrir la figure PNG</a></p>
</section>"""
            )
        page = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Vues spectrales par test - detecteur TCR</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0 auto;
         max-width: 1180px; padding: 24px; color: #1c2733; background: #f6f8fb; }}
  h1 {{ margin-top: 0; }}
  .intro {{ background: white; border: 1px solid #dde4ec; border-radius: 10px;
            padding: 16px 20px; line-height: 1.5; }}
  code {{ background: #eef2f6; padding: 1px 5px; border-radius: 4px; }}
  nav {{ margin: 18px 0; font-size: 12px; line-height: 2; }}
  nav a {{ color: #215b9a; text-decoration: none; margin-right: 4px; }}
  .card {{ background: white; border: 1px solid #dde4ec; border-radius: 10px;
           padding: 16px 20px; margin: 22px 0; }}
  .card h2 {{ margin: 0 0 10px; font-size: 20px; }}
  .case {{ font-weight: 400; color: #5b6b7d; font-size: 15px; }}
  .card img {{ width: 100%; height: auto; border: 1px solid #e3e8ef; border-radius: 6px; }}
  table.mini {{ border-collapse: collapse; margin: 10px 0; font-size: 12.5px; width: 100%; }}
  table.mini th, table.mini td {{ border: 1px solid #e1e6ed; padding: 4px 7px; text-align: left; }}
  table.mini th {{ background: #f2f5f9; }}
  .ok {{ color: #116b2d; font-weight: 600; }}
  .ko {{ color: #b42318; font-weight: 600; }}
  .links {{ font-size: 12.5px; }}
  footer {{ color: #5b6b7d; font-size: 12.5px; margin: 28px 0; }}
</style>
</head>
<body>
<h1>Vues spectrales par test — entrée exacte du réseau</h1>
<div class="intro">
<p>Pour chacun des {len(records)} signaux du jeu de test, la figure montre
le <strong>canal 0 tel qu'injecté au réseau</strong> :
<code>clip((spectre_dB corrigé Fs=1 MHz - {norm['mean']:.3f}) / {norm['std']:.3f}, -8, 8)</code>,
tracé sur l'axe fréquentiel en bande de base propre au Fs de chaque test.
Le spectre en dB/Hz est ramené à Fs = 1 MHz par ajout de
<code>10·log10(Fs/1 MHz)</code> avant normalisation. Le canal 1 (non tracé) est la rampe
linéaire <code>[-1, 1)</code> sur {test_ds.n_fft} points. Les traits pleins
indiquent les fréquences vraies, les pointillés les fréquences estimées. Le
panneau inférieur de chaque figure et les tableaux ci-dessous indiquent les
résultats obtenus sur cette vue.</p>
<p>Seuil de présence : {threshold:.2f}. Données détaillées :
<a href="results.csv">results.csv</a>.</p>
</div>
<nav><strong>Accès rapide :</strong> {nav}</nav>
{''.join(cards)}
<footer>Généré par tcr_views.py — {len(records)} tests.</footer>
</body>
</html>
"""
        (view_dir / "index.html").write_text(page, encoding="utf-8")

    return summary


if __name__ == "__main__":
    from tcr_nn import load_dataset, load_model, predict_dataset

    import argparse

    p = argparse.ArgumentParser(description="Vues spectrales par test du detecteur TCR")
    p.add_argument("--train-data", type=Path, default=Path("data/train"))
    p.add_argument("--test-data", type=Path, default=Path("data/test"))
    p.add_argument("--model", type=Path, default=Path("models/detector.pt"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    train_data = load_dataset(args.train_data)
    test_data = load_dataset(args.test_data)
    device = None if args.device == "auto" else args.device
    model, checkpoint = load_model(args.model, device=device)
    norm = checkpoint["norm"]
    symbol_rates = tuple(int(r) for r in checkpoint["symbol_rates"])
    fs = float(checkpoint.get("fs", 1_000_000.0))
    n_fft = int(checkpoint["n_fft"])
    test_ds = TCRSpectrumDataset(
        test_data, norm=norm, symbol_rates=symbol_rates, fs=fs, n_fft=n_fft
    )
    pred = predict_dataset(model, test_ds, device=device)
    info = write_test_views(test_ds, pred, args.out, threshold=args.threshold)
    print(json.dumps(info, indent=2, ensure_ascii=False))

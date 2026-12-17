#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Application du detecteur TCR a un fichier IQ reel + descripteur JSON.

Exemple :
    python infer.py --iq data/test/iq/sample_0000.json
    python infer.py --iq acquisition.iq.json --out resultat.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from tcr_nn import (
    COMPONENTS,
    INDEX_NAMES,
    load_model,
)
from tcr_features import VIDEO_N_BINS
from tcr_pll import (
    PLL_DEFAULT_TWO_BL_HZ,
    PLL_TWO_BL_CHOICES_HZ,
    compute_video_feature,
)
from tcr_sim import (
    INTELSAT_MINOR_LABELS,
    INTELSAT_MINOR_TONES_HZ,
    STANDARD_LABELS,
    STANDARDS,
    averaged_spectrum,
    corrected_psd_db,
    read_iq,
)

COMPONENT_LABELS = {
    "carrier": "Porteuse globale",
    "tm": "Telemetrie (TM)",
    "major": "Ton majeur",
    "minor": "Ton mineur",
}
INDEX_LABELS = {"tm": "indice TM", "major": "indice majeur", "minor": "indice mineur"}


def _descriptor_fs(desc: dict[str, Any], default: float) -> float:
    for key in ("sample_rate_hz", "fs_hz", "fs", "sample_rate"):
        if key in desc:
            return float(desc[key])
    return float(default)


def infer_file(
    iq_path: str | Path,
    model_path: str | Path,
    n_avg: int | None = None,
    threshold: float = 0.5,
    device: str | None = None,
    two_bl_hz: float = PLL_DEFAULT_TWO_BL_HZ,
) -> dict[str, Any]:
    iq_path = Path(iq_path)
    if iq_path.suffix == ".json":
        desc_path = iq_path
    else:
        desc_path = iq_path.with_suffix(".json")
    iq, desc = read_iq(desc_path)
    result, _, _ = infer_iq(
        iq,
        desc,
        model_path,
        n_avg=n_avg,
        threshold=threshold,
        device=device,
        file_label=str(desc_path),
        two_bl_hz=two_bl_hz,
    )
    return result


def infer_iq(
    iq: np.ndarray,
    desc: dict[str, Any],
    model_path: str | Path,
    n_avg: int | None = None,
    threshold: float = 0.5,
    device: str | None = None,
    file_label: str = "<IQ>",
    model_bundle: tuple[Any, dict[str, Any]] | None = None,
    two_bl_hz: float = PLL_DEFAULT_TWO_BL_HZ,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Analyse un signal IQ deja en memoire.

    Retourne (resultat, spectre_moyen_dB, frequences_Hz). Le resultat a le
    meme format que celui produit par infer_file pour un fichier reel.
    """
    iq = np.asarray(iq, dtype=np.complex64)
    if model_bundle is not None:
        model, checkpoint = model_bundle
    else:
        model, checkpoint = load_model(model_path, device=device)
    model_device = next(model.parameters()).device
    n_fft = int(checkpoint["n_fft"])
    fs_train = float(checkpoint.get("fs", 1_000_000.0))
    fs = _descriptor_fs(desc, fs_train)
    fs_range = checkpoint.get("fs_range")
    if fs_range:
        lo, hi = float(fs_range[0]), float(fs_range[1])
        if fs < lo * (1.0 - 1e-6) or fs > hi * (1.0 + 1e-6):
            print(
                f"ATTENTION : Fs du fichier = {fs:.0f} Hz, hors plage d'entrainement "
                f"[{lo:.0f}, {hi:.0f}] Hz. L'estimation peut etre moins fiable."
            )
    elif abs(fs - fs_train) > 1e-6:
        print(
            f"ATTENTION : Fs du fichier = {fs:.0f} Hz, Fs d'entrainement = {fs_train:.0f} Hz. "
            "Le modele a ete entraine pour un Fs fixe."
        )

    n_avail = len(iq) // n_fft
    if n_avail < 1:
        raise ValueError(f"Signal trop court pour une FFT de {n_fft} points ({len(iq)} ech.)")
    if n_avg is None:
        n_avg = int(desc.get("n_averages") or min(n_avail, 256))
    n_avg = max(1, min(int(n_avg), n_avail))

    spectrum_db, freqs = averaged_spectrum(iq, fs, n_fft=n_fft, n_avg=n_avg)
    norm = checkpoint["norm"]
    spectrum_feat = corrected_psd_db(spectrum_db, fs)
    x_db = np.clip((spectrum_feat - norm["mean"]) / norm["std"], -8.0, 8.0).astype(
        np.float32
    )
    ramp = np.linspace(-1.0, 1.0 - 2.0 / n_fft, n_fft, dtype=np.float32)
    x = torch.from_numpy(np.stack([x_db, ramp], axis=0))[None].to(model_device)

    # Premiere passe RF (sans video) pour obtenir une frequence de porteuse.
    use_video = bool(getattr(model, "use_video", False)) and bool(
        checkpoint.get("has_video", getattr(model, "use_video", False))
    )
    with torch.inference_mode():
        out = model(x, None)
        dec = model.decode(out, fs)

    # Chaine PLL(2BL) -> demodulation PM -> spectre video haute resolution.
    p_pres0 = dec["presence_prob"][0].detach().cpu().numpy()
    freq0 = dec["freq_hz"][0].detach().cpu().numpy()
    video_info: dict[str, Any] | None = None
    video_norm = np.zeros((1, VIDEO_N_BINS), dtype=np.float32)
    if use_video and bool(p_pres0[0] >= threshold):
        video_db, video_info = compute_video_feature(
            iq,
            fs,
            f_init_hz=float(freq0[0]),
            two_bl_hz=float(two_bl_hz),
            n_bins=int(getattr(model, "n_video_bins", VIDEO_N_BINS)),
            search_hz=10_000.0,
        )
        v_mean = checkpoint.get("norm", {}).get("video_mean")
        v_std = checkpoint.get("norm", {}).get("video_std")
        if v_mean is not None and v_std is not None and float(v_std) > 0:
            v_norm = (video_db - float(v_mean)) / float(v_std)
            video_norm = np.clip(v_norm, -8.0, 8.0).astype(np.float32)[None, :]
        with torch.inference_mode():
            video_t = torch.from_numpy(video_norm).to(model_device)
            out = model(x, video_t)
            dec = model.decode(out, fs)
    elif not use_video:
        video_info = None

    symbol_rates = tuple(int(r) for r in checkpoint["symbol_rates"])
    p_pres = dec["presence_prob"][0].detach().cpu().numpy()
    freq_hz = dec["freq_hz"][0].detach().cpu().numpy()
    index = dec["index"][0].detach().cpu().numpy()
    snr_db = float(dec["snr_db"][0].detach().cpu().numpy())
    rate_class = int(dec["rate_class"][0].detach().cpu().numpy())
    rate_prob = dec["rate_prob"][0].detach().cpu().numpy()
    has_encoding = bool(checkpoint.get("has_encoding", True))
    encoding_prob = float(dec["encoding_prob"][0].detach().cpu().numpy())
    encoding_class = int(dec["encoding_class"][0].detach().cpu().numpy())

    has_extended = bool(checkpoint.get("has_extended", "standard_class" in dec))
    if has_extended and "standard_class" in dec:
        std_prob = dec["standard_prob"][0].detach().cpu().numpy()
        std_class = int(dec["standard_class"][0].detach().cpu().numpy())
        standard = STANDARDS[std_class]
        mt_prob = dec["minor_tone_prob"][0].detach().cpu().numpy()
        mt_class = int(dec["minor_tone_class"][0].detach().cpu().numpy())
        rate_cont_hz = float(dec["rate_hz_cont"][0].detach().cpu().numpy())
    else:
        standard = "ESA"
        std_prob = np.array([1.0, 0.0], dtype=np.float64)
        mt_prob = np.full(len(INTELSAT_MINOR_TONES_HZ), 1.0 / len(INTELSAT_MINOR_TONES_HZ))
        mt_class = 0
        rate_cont_hz = float(symbol_rates[rate_class])

    carrier_present = bool(p_pres[0] >= threshold)
    result: dict[str, Any] = {
        "file": file_label,
        "device": str(model_device),
        "fs_hz": float(fs),
        "n_fft": n_fft,
        "n_averages": n_avg,
        "threshold": float(threshold),
        "carrier_present": carrier_present,
        "carrier_presence_prob": float(p_pres[0]),
        "carrier_offset_hz": float(freq_hz[0]),
        "snr_db": snr_db,
        "snr_estimate_db": snr_db,
        "standard": standard,
        "standard_label": STANDARD_LABELS.get(standard, standard),
        "standard_probs": {
            STANDARDS[i]: float(std_prob[i]) for i in range(len(STANDARDS))
        },
        "standard_prob_esa": float(std_prob[0]),
        "standard_prob_intelsat": float(std_prob[1]) if len(std_prob) > 1 else 0.0,
        "pll_2bl_hz": float(two_bl_hz),
        "pll_2bl_choices_hz": [float(v) for v in PLL_TWO_BL_CHOICES_HZ],
        "pll_info": video_info["pll"] if video_info else None,
    }
    for j, name in enumerate(INDEX_NAMES, start=1):
        present = bool(p_pres[j] >= threshold)
        compp = COMPONENTS[j]
        result[f"{compp}_present"] = present
        result[f"{compp}_presence_prob"] = float(p_pres[j])
        result[f"{compp}_mod_index"] = float(index[j - 1])
        result[f"{name}_mod_index"] = float(index[j - 1])
        if name == "tm":
            result["tm_subcarrier_hz"] = float(freq_hz[j])
            result["tm_subcarrier_rel_hz"] = float(freq_hz[j] - freq_hz[0])
        else:
            result[f"{name}_freq_hz"] = float(freq_hz[j])
            result[f"{name}_freq_rel_hz"] = float(freq_hz[j] - freq_hz[0])
    result["tm_symbol_rate_cont_hz"] = rate_cont_hz
    if standard == "Intelsat":
        result["tm_symbol_rate"] = int(round(rate_cont_hz))
    else:
        result["tm_symbol_rate"] = int(symbol_rates[rate_class])
    result["tm_symbol_rate_prob"] = float(rate_prob[rate_class])
    result["tm_symbol_rate_probs"] = {
        str(int(r)): float(p) for r, p in zip(symbol_rates, rate_prob)
    }
    result["tm_encoding"] = (
        ("SP" if encoding_class == 1 else "NRZ") if has_encoding else None
    )
    result["tm_encoding_prob"] = encoding_prob if has_encoding else None
    result["tm_sp_prob"] = encoding_prob if has_encoding else None
    result["tm_encoding_probs"] = (
        {"NRZ": 1.0 - encoding_prob, "SP": encoding_prob}
        if has_encoding
        else None
    )

    # Champs "presence" attendus par la specification (noms explicites).
    result["presence_porteuse"] = result["carrier_present"]
    result["offset_frequence_porteuse_hz"] = result["carrier_offset_hz"]
    result["presence_tm"] = result["tm_present"]
    result["indice_modulation_tm"] = result["tm_mod_index"]
    result["frequence_sous_porteuse_tm_hz"] = result["tm_subcarrier_hz"]
    result["debit_symbole_tm"] = result["tm_symbol_rate"]
    if result["tm_encoding"] is not None:
        result["codage_tm"] = result["tm_encoding"]
    result["presence_ton_majeur"] = result["major_present"]
    result["indice_modulation_ton_majeur"] = result["major_mod_index"]
    result["frequence_ton_majeur_hz"] = result["major_freq_hz"]
    result["presence_ton_mineur"] = result["minor_present"]
    result["indice_modulation_ton_mineur"] = result["minor_mod_index"]
    result["frequence_ton_mineur_hz"] = result["minor_freq_hz"]
    result["minor_tone_class"] = int(mt_class) if has_extended else None
    result["minor_tone_class_label"] = (
        INTELSAT_MINOR_LABELS[mt_class] if has_extended else None
    )
    result["minor_tone_class_hz"] = (
        float(INTELSAT_MINOR_TONES_HZ[mt_class]) if has_extended else None
    )
    result["minor_tone_class_prob"] = float(mt_prob[mt_class]) if has_extended else None
    result["minor_tone_class_probs"] = (
        {
            INTELSAT_MINOR_LABELS[i]: float(mt_prob[i])
            for i in range(len(INTELSAT_MINOR_LABELS))
        }
        if has_extended
        else None
    )
    # Alias francais pour les nouveaux champs Intelsat / norme / 2BL.
    result["norme"] = result["standard_label"]
    result["debit_symbole_tm_continu_hz"] = result["tm_symbol_rate_cont_hz"]
    result["bande_boucle_2bl_hz"] = result["pll_2bl_hz"]
    result["classe_ton_mineur"] = result["minor_tone_class_label"]
    if result["tm_encoding"] is not None and "codage_tm" not in result:
        result["codage_tm"] = result["tm_encoding"]
    return result, spectrum_db, freqs


def print_result(result: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"Fichier      : {result['file']}")
    print(f"Peripherique : {result.get('device', '-')}")
    print(f"Fs           : {result['fs_hz']:.0f} Hz   FFT : {result['n_fft']}   salves : {result['n_averages']}")
    print("-" * 72)
    if not result["carrier_present"]:
        print(f"PORTEUSE GLOBALE : ABSENTE (p={result['carrier_presence_prob']:.3f})")
        print("Aucun signal TCR detecte dans cette acquisition.")
        print("=" * 72)
        return

    print(f"PORTEUSE GLOBALE : PRESENTE (p={result['carrier_presence_prob']:.3f})")
    print(f"  norme                      : {result.get('standard_label', result.get('standard', 'ESA/ECSS'))}")
    print(f"  offset de frequence        : {result['carrier_offset_hz']/1e3:+.3f} kHz")
    print(f"  SNR estime                 : {result['snr_db']:.2f} dB")
    if result.get("pll_info"):
        print(f"  PLL 2BL                    : {result.get('pll_2bl_hz', 0):.0f} Hz")
    print()

    def line(name: str, present: bool, prob: float) -> str:
        return f"  {COMPONENT_LABELS[name]:<17}: {'PRESENT' if present else 'ABSENT ':8s} (p={prob:.3f})"

    # Telemesure
    print(line("tm", result["tm_present"], result["tm_presence_prob"]))
    if result["tm_present"]:
        print(f"    {INDEX_LABELS['tm']:<22}: {result['tm_mod_index']:.3f} rad")
        print(f"    frequence sous-porteuse : {result['tm_subcarrier_rel_hz']/1e3:.3f} kHz (relative)")
        print(f"                              {result['tm_subcarrier_hz']/1e3:.3f} kHz (absolue)")
        if result.get("standard") == "Intelsat":
            print(
                f"    debit symbole           : {result['tm_symbol_rate']} bauds "
                f"(estimation continue {result['tm_symbol_rate_cont_hz']:.1f} bauds)"
            )
        else:
            print(
                f"    debit symbole           : {result['tm_symbol_rate']} bauds "
                f"(p={result['tm_symbol_rate_prob']:.3f})"
            )
        if result.get("tm_encoding") is not None:
            enc_label = "SP (Manchester)" if result["tm_encoding"] == "SP" else "NRZ"
            print(
                f"    codage TM               : {enc_label} "
                f"(p_SP={result['tm_sp_prob']:.3f})"
            )
    print()

    # Ton majeur
    print(line("major", result["major_present"], result["major_presence_prob"]))
    if result["major_present"]:
        print(f"    {INDEX_LABELS['major']:<22}: {result['major_mod_index']:.3f} rad")
        print(f"    frequence               : {result['major_freq_rel_hz']/1e3:.3f} kHz (relative)")
        print(f"                              {result['major_freq_hz']/1e3:.3f} kHz (absolue)")
    print()

    # Ton mineur
    print(line("minor", result["minor_present"], result["minor_presence_prob"]))
    if result["minor_present"]:
        print(f"    {INDEX_LABELS['minor']:<22}: {result['minor_mod_index']:.3f} rad")
        print(f"    frequence               : {result['minor_freq_rel_hz']/1e3:.3f} kHz (relative)")
        print(f"                              {result['minor_freq_hz']/1e3:.3f} kHz (absolue)")
        if result.get("minor_tone_class_label") is not None:
            print(
                f"    classe Intelsat         : {result['minor_tone_class_label']} Hz "
                f"(p={result['minor_tone_class_prob']:.3f})"
            )
    print("=" * 72)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Detection TCR sur un fichier IQ + JSON")
    p.add_argument("--iq", type=Path, required=True, help="fichier .json descripteur (ou .iq)")
    p.add_argument("--model", type=Path, default=Path("models/detector.pt"))
    p.add_argument("--n-avg", type=int, default=None, help="nombre de salves moyennees")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--two-bl",
        type=float,
        default=PLL_DEFAULT_TWO_BL_HZ,
        help="bande de boucle PLL 2BL en Hz (10, 30, 100, 300, 1000 ou 3000)",
    )
    p.add_argument("--out", type=Path, default=None, help="sauvegarde du resultat en JSON")
    p.add_argument("--plot", type=Path, default=None, help="figure spectre + detections (PNG)")
    return p


def _plot(result: dict[str, Any], iq_path: Path, n_avg: int, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    desc_path = iq_path if iq_path.suffix == ".json" else iq_path.with_suffix(".json")
    iq, desc = read_iq(desc_path)
    n_fft = int(result["n_fft"])
    fs = float(result["fs_hz"])
    spectrum_db, freqs = averaged_spectrum(iq, fs, n_fft=n_fft, n_avg=n_avg)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(freqs / 1e3, spectrum_db, lw=0.8)
    if result["carrier_present"]:
        ax.axvline(result["carrier_offset_hz"] / 1e3, color="k", ls="--", lw=1, label="porteuse")
    if result["tm_present"]:
        ax.axvline(result["tm_subcarrier_hz"] / 1e3, color="C1", ls=":", lw=1.2, label="TM")
    if result["major_present"]:
        ax.axvline(result["major_freq_hz"] / 1e3, color="C2", ls="-.", lw=1.2, label="majeur")
    if result["minor_present"]:
        ax.axvline(result["minor_freq_hz"] / 1e3, color="C3", ls="--", lw=1.2, label="mineur")
    ax.set_xlabel("Frequence (kHz)")
    ax.set_ylabel("Densite spectrale (dB/Hz)")
    ax.set_title(f"Detection TCR - {desc_path.name}")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    device = None if args.device == "auto" else args.device
    result = infer_file(
        args.iq,
        args.model,
        n_avg=args.n_avg,
        threshold=args.threshold,
        device=device,
        two_bl_hz=args.two_bl,
    )
    print_result(result)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Resultat JSON : {args.out}")
    if args.plot is not None:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        _plot(result, Path(args.iq), int(result["n_averages"]), args.plot)
        print(f"Figure : {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

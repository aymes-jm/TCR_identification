#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interface graphique d'analyse TCR (fichier IQ ou signal simule).

Permet d'ouvrir un fichier IQ via son descripteur JSON ou de simuler un signal,
puis affiche le spectre, l'entree exacte du reseau et les parametres resultants
de l'analyse.

Exemple :
    python tcr_gui.py
    python tcr_gui.py --model models_3000/detector.pt --iq data/test/iq/sample_0000.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from infer import infer_iq
from tcr_nn import load_model
from tcr_pll import (
    PLL_DEFAULT_TWO_BL_HZ,
    PLL_TWO_BL_CHOICES_HZ,
    compute_video_spectrum,
)
from tcr_sim import (
    FS_RANGE_HZ,
    STANDARD_LABELS,
    SimConfig,
    read_iq,
    sample_params,
    synthesize,
)

ROOT = Path(__file__).resolve().parent

COLORS = {
    "carrier": "#222222",
    "tm": "#d97706",
    "major": "#2e8b57",
    "minor": "#c0392b",
}
LABELS = {
    "carrier": "Porteuse",
    "tm": "TM",
    "major": "Majeur",
    "minor": "Mineur",
}

# (libelle affiche dans la liste deroulante, nom de cas force ou None)
STANDARD_CHOICES: list[tuple[str, str | None]] = [
    ("Aléatoire (ESA/Intelsat)", None),
    ("ESA/ECSS", "ESA"),
    ("Intelsat/COMSAT", "Intelsat"),
]
SIM_CHOICES: list[tuple[str, str | None]] = [
    ("Aléatoire (cas tiré au hasard)", None),
    ("carrier — porteuse seule", "carrier"),
    ("tm — porteuse + télémesure", "tm"),
    ("major — porteuse + ton majeur", "major"),
    ("tm+major — télémesure + ton majeur", "tm+major"),
    ("tm+major+minor — télémesure + tons majeur et mineur", "tm+major+minor"),
    ("major+minor — tons majeur et mineur", "major+minor"),
    ("noise — bruit seul (sans porteuse)", "noise"),
]


def default_model_path() -> Path:
    for cand in (
        ROOT / "models_varfs" / "detector.pt",
        ROOT / "models_3000" / "detector.pt",
        ROOT / "models_2000" / "detector.pt",
        ROOT / "models" / "detector.pt",
    ):
        if cand.exists():
            return cand
    return ROOT / "models_varfs" / "detector.pt"


def _fmt_freq(hz: float) -> str:
    return f"{hz / 1e3:+.3f} kHz  ({hz:+.1f} Hz)"


def simulate_iq(
    case: str | None = None,
    seed: int | None = None,
    n_avg: int | None = None,
    standard: str | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any], int]:
    """Simule un signal TCR en memoire (sans ecriture disque)."""
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2**31 - 1))
    rng = np.random.default_rng(int(seed))
    cfg = SimConfig(fixed_n_avg=n_avg, fs_range=FS_RANGE_HZ)
    params = sample_params(rng, cfg, force_case=case, force_standard=standard)
    n_avg_used = int(cfg.n_avg_for(rng))
    fs = cfg.fs_for(rng)
    n_samples = n_avg_used * cfg.n_fft
    iq = synthesize(params, cfg, n_samples, rng, fs=fs)
    desc: dict[str, Any] = {
        "sample_rate_hz": float(fs),
        "fs_hz": float(fs),
        "n_fft": int(cfg.n_fft),
        "n_samples": int(n_samples),
        "n_averages": n_avg_used,
        "dtype": "float32",
        "format": "complex_interleaved_float32 (memoire)",
    }
    return iq, desc, params, int(seed)


def result_blocks(result: dict[str, Any]) -> list[tuple[str, str]]:
    """Lignes du panneau d'analyse : liste (texte, tag de style)."""
    blocks: list[tuple[str, str]] = []

    def add(text: str, tag: str = "field") -> None:
        blocks.append((text, tag))

    add(f"Source       : {result['file']}", "field")
    add(f"Périphérique : {result.get('device', '-')}", "field")
    add(
        f"Fs           : {result['fs_hz']:,.0f} Hz | FFT : {result['n_fft']} | "
        f"salves : {result['n_averages']} | seuil : {result['threshold']:.3f}".replace(",", " "),
        "field",
    )
    add("")
    add("— PARAMÈTRES RÉSULTANT DE L'ANALYSE —", "title")
    add("")

    carrier_p = float(result["carrier_presence_prob"])
    if not result["carrier_present"]:
        add(f"PORTEUSE GLOBALE : ABSENTE  (p = {carrier_p:.3f})", "ko")
        add("Aucun signal TCR détecté dans cette acquisition (classe bruit).", "warn")
        return blocks

    add(f"PORTEUSE GLOBALE : PRÉSENTE  (p = {carrier_p:.3f})", "ok")
    std_label = result.get("standard_label", "ESA/ECSS")
    add(f"  Norme               : {std_label}")
    add(f"  Offset de fréquence : {_fmt_freq(result['carrier_offset_hz'])}")
    add(f"  SNR estimé          : {result['snr_db']:.2f} dB")
    if result.get("pll_2bl_hz") is not None:
        add(f"  Bande de boucle 2BL : {float(result['pll_2bl_hz']):.0f} Hz")
    add("")

    # Telemetrie
    p = float(result["tm_presence_prob"])
    if result["tm_present"]:
        add(f"TÉLÉMÉTRIE (TM) : PRÉSENTE  (p = {p:.3f})", "ok")
        add(f"  Indice de modulation : {result['tm_mod_index']:.3f} rad")
        add(f"  Sous-porteuse rel.   : {_fmt_freq(result['tm_subcarrier_rel_hz'])}")
        add(f"  Sous-porteuse abs.   : {_fmt_freq(result['tm_subcarrier_hz'])}")
        if result.get("standard") == "Intelsat":
            add(
                f"  Débit symbole        : {result['tm_symbol_rate']} bauds  "
                f"(continu {float(result.get('tm_symbol_rate_cont_hz', 0.0)):.1f} bauds)"
            )
        else:
            add(
                f"  Débit symbole        : {result['tm_symbol_rate']} bauds  "
                f"(p = {result['tm_symbol_rate_prob']:.3f})"
            )
            probs = result.get("tm_symbol_rate_probs", {})
            if probs:
                txt = "  Probabilités débit   : " + " | ".join(
                    f"{r}: {pr:.3f}" for r, pr in probs.items()
                )
                add(txt, "muted")
        if result.get("tm_encoding") is not None:
            enc = str(result["tm_encoding"])
            enc_label = "SP (Manchester)" if enc == "SP" else "NRZ"
            p_sp = result.get("tm_sp_prob")
            prob_txt = f"  (p_SP = {float(p_sp):.3f})" if p_sp is not None else ""
            add(f"  Codage TM            : {enc_label}{prob_txt}")
    else:
        add(f"TÉLÉMÉTRIE (TM) : ABSENTE  (p = {p:.3f})", "ko")
    add("")

    # Ton majeur
    p = float(result["major_presence_prob"])
    if result["major_present"]:
        add(f"TON MAJEUR : PRÉSENT  (p = {p:.3f})", "ok")
        add(f"  Indice de modulation : {result['major_mod_index']:.3f} rad")
        add(f"  Fréquence relative   : {_fmt_freq(result['major_freq_rel_hz'])}")
        add(f"  Fréquence absolue    : {_fmt_freq(result['major_freq_hz'])}")
    else:
        add(f"TON MAJEUR : ABSENT  (p = {p:.3f})", "ko")
    add("")

    # Ton mineur
    p = float(result["minor_presence_prob"])
    if result["minor_present"]:
        add(f"TON MINEUR : PRÉSENT  (p = {p:.3f})", "ok")
        add(f"  Indice de modulation : {result['minor_mod_index']:.3f} rad")
        add(f"  Fréquence relative   : {_fmt_freq(result['minor_freq_rel_hz'])}")
        add(f"  Fréquence absolue    : {_fmt_freq(result['minor_freq_hz'])}")
        if result.get("minor_tone_class_label") is not None:
            add(
                f"  Classe Intelsat      : {result['minor_tone_class_label']} Hz  "
                f"(p = {float(result.get('minor_tone_class_prob', 0.0)):.3f})"
            )
    else:
        add(f"TON MINEUR : ABSENT  (p = {p:.3f})", "ko")
    return blocks


def result_text(result: dict[str, Any]) -> str:
    return "\n".join(line for line, _ in result_blocks(result)) + "\n"


def truth_blocks(
    params: dict[str, Any],
    seed: int,
    n_avg: int,
    fs: float,
    n_fft: int,
) -> list[tuple[str, str]]:
    """Parametres de verite du signal simule."""
    blocks: list[tuple[str, str]] = []

    def add(text: str, tag: str = "field") -> None:
        blocks.append((text, tag))

    n_samples = n_avg * n_fft
    add(f"Simulation — graine {seed}", "title")
    std = str(params.get("standard", "ESA"))
    add(f"Cas simulé : {params['case']} — norme {STANDARD_LABELS.get(std, std)}", "field")
    add(
        f"Fs : {fs:,.0f} Hz | FFT : {n_fft} | salves : {n_avg} | échantillons : {n_samples:,}".replace(
            ",", " "
        ),
        "field",
    )
    add("")
    add("— PARAMÈTRES VRAIS (SIMULATION) —", "title")
    add("")
    if not params["carrier_present"]:
        add("PORTEUSE GLOBALE : ABSENTE", "ko")
    else:
        add("PORTEUSE GLOBALE : PRÉSENTE", "ok")
        add(f"  Offset de fréquence : {_fmt_freq(params['carrier_offset_hz'])}")
        add(f"  SNR                  : {params['snr_db']:.2f} dB")
    add("")
    if params["tm_present"]:
        add("TÉLÉMÉTRIE (TM) : PRÉSENTE", "ok")
        add(f"  Indice de modulation : {params['tm_mod_index']:.3f} rad")
        add(f"  Sous-porteuse rel.   : {_fmt_freq(params['tm_subcarrier_rel_hz'])}")
        add(f"  Sous-porteuse abs.   : {_fmt_freq(params['tm_subcarrier_hz'])}")
        sr = params["tm_symbol_rate"]
        sr_txt = f"{sr:.1f} bauds" if not float(sr).is_integer() else f"{int(sr)} bauds"
        add(f"  Débit symbole        : {sr_txt}")
        if params.get("tm_encoding"):
            add(f"  Codage               : {params['tm_encoding']}")
    else:
        add("TÉLÉMÉTRIE (TM) : ABSENTE", "ko")
    add("")
    if params["major_present"]:
        add("TON MAJEUR : PRÉSENT", "ok")
        add(f"  Indice de modulation : {params['major_mod_index']:.3f} rad")
        add(f"  Fréquence relative   : {_fmt_freq(params['major_freq_rel_hz'])}")
        add(f"  Fréquence absolue    : {_fmt_freq(params['major_freq_hz'])}")
    else:
        add("TON MAJEUR : ABSENT", "ko")
    add("")
    if params["minor_present"]:
        add("TON MINEUR : PRÉSENT", "ok")
        add(f"  Indice de modulation : {params['minor_mod_index']:.3f} rad")
        add(f"  Fréquence relative   : {_fmt_freq(params['minor_freq_rel_hz'])}")
        add(f"  Fréquence absolue    : {_fmt_freq(params['minor_freq_hz'])}")
        mt_cls = params.get("minor_tone_class", -1)
        if std == "Intelsat" and int(mt_cls) >= 0:
            from tcr_sim import INTELSAT_MINOR_LABELS
            add(f"  Classe Intelsat      : {INTELSAT_MINOR_LABELS[int(mt_cls)]} Hz", "muted")
        submod = params.get("minor_submod")
        if submod is not None:
            add(
                f"  Sous-harmonique      : {submod['freq_hz']:.0f} Hz, "
                f"indice {submod['index_rad']:.3f} rad",
                "muted",
            )
    else:
        add("TON MINEUR : ABSENT", "ko")
    return blocks


def _resolve_path(text: str) -> Path:
    p = Path(text).expanduser()
    if not p.is_absolute() and not p.exists():
        alt = ROOT / p
        if alt.exists():
            return alt
    return p


class TcrGui:
    def __init__(self, root: tk.Tk, model_path: Path | None = None, device: str = "auto") -> None:
        self.root = root
        self.root.title("TCR — Analyse IQ et spectre")
        self.root.geometry("1360x860")
        self.root.minsize(1040, 660)

        self._bundle_key: tuple[str, str] | None = None
        self._bundle: tuple[Any, dict[str, Any]] | None = None
        self.last_result: dict[str, Any] | None = None
        self.last_truth: tuple[dict[str, Any], int, int, float, int] | None = None
        self.last_video: dict[str, Any] | None = None

        self._build_variables(model_path, device)
        self._build_layout()
        self._draw_placeholder()

    # ------------------------------------------------------------------ UI
    def _build_variables(self, model_path: Path | None, device: str) -> None:
        model = model_path if model_path is not None else default_model_path()
        try:
            model_txt = str(model.resolve().relative_to(ROOT))
        except ValueError:
            model_txt = str(model)
        self.model_var = tk.StringVar(value=model_txt)
        self.device_var = tk.StringVar(value=device if device in ("auto", "cuda", "cpu") else "auto")
        self.threshold_var = tk.StringVar(value="0.5")
        self.navg_var = tk.StringVar(value="auto")
        self.case_var = tk.StringVar(value=SIM_CHOICES[0][0])
        self.standard_var = tk.StringVar(value=STANDARD_CHOICES[0][0])
        self.two_bl_var = tk.StringVar(value=f"{PLL_DEFAULT_TWO_BL_HZ:.0f}")
        self.seed_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Prêt — ouvrez un descripteur JSON ou simulez un signal.")

    def _build_layout(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("DejaVu Sans", 14, "bold"))
        style.configure("Status.TLabel", foreground="#555555")
        style.configure("Accent.TButton", font=("DejaVu Sans", 10, "bold"))

        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=1)

        header = ttk.Frame(outer)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Analyse TCR — fichier IQ ou simulation", style="Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(header, textvariable=self.status_var, style="Status.TLabel").grid(
            row=0, column=1, sticky="e", padx=(10, 0)
        )

        # --- Source -----------------------------------------------------
        src = ttk.LabelFrame(outer, text="Source du signal", padding=(8, 6))
        src.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(
            src,
            text="Ouvrir un fichier IQ (JSON)…",
            style="Accent.TButton",
            command=self.open_file_dialog,
        ).grid(row=0, column=0, padx=(0, 10))
        ttk.Separator(src, orient="vertical").grid(row=0, column=1, sticky="ns", padx=4)
        ttk.Label(src, text="ou simuler :").grid(row=0, column=2, padx=(8, 4))
        ttk.Label(src, text="Cas").grid(row=0, column=3, padx=(4, 2))
        ttk.Combobox(
            src,
            textvariable=self.case_var,
            values=[label for label, _ in SIM_CHOICES],
            width=43,
            state="readonly",
        ).grid(row=0, column=4, padx=(0, 10))
        ttk.Label(src, text="Graine").grid(row=0, column=5, padx=(4, 2))
        ttk.Entry(src, textvariable=self.seed_var, width=10).grid(row=0, column=6, padx=(0, 8))
        ttk.Button(src, text="Simuler et analyser", command=self.simulate_and_analyze).grid(
            row=0, column=7, padx=(0, 8)
        )
        self.export_btn = ttk.Button(
            src, text="Exporter résultat JSON…", command=self.export_result, state="disabled"
        )
        self.export_btn.grid(row=0, column=8)
        ttk.Label(src, text="Norme :").grid(row=1, column=2, padx=(8, 4), pady=(5, 0), sticky="e")
        ttk.Combobox(
            src,
            textvariable=self.standard_var,
            values=[label for label, _ in STANDARD_CHOICES],
            width=24,
            state="readonly",
        ).grid(row=1, column=3, columnspan=2, sticky="w", pady=(5, 0))
        ttk.Label(src, text="Boucle PLL 2BL (Hz) :").grid(
            row=1, column=5, padx=(4, 2), pady=(5, 0), sticky="e"
        )
        ttk.Combobox(
            src,
            textvariable=self.two_bl_var,
            values=[f"{v:.0f}" for v in PLL_TWO_BL_CHOICES_HZ],
            width=8,
            state="readonly",
        ).grid(row=1, column=6, sticky="w", pady=(5, 0))

        # --- Parametres -------------------------------------------------
        cfg = ttk.LabelFrame(outer, text="Modèle et prétraitement", padding=(8, 6))
        cfg.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(cfg, text="Modèle :").grid(row=0, column=0, padx=(0, 4))
        ttk.Entry(cfg, textvariable=self.model_var, width=42).grid(row=0, column=1, padx=(0, 4))
        ttk.Button(cfg, text="Parcourir…", command=self.browse_model).grid(row=0, column=2, padx=(0, 14))
        ttk.Label(cfg, text="Périphérique :").grid(row=0, column=3, padx=(0, 4))
        ttk.Combobox(
            cfg, textvariable=self.device_var, values=("auto", "cuda", "cpu"), width=6, state="readonly"
        ).grid(row=0, column=4, padx=(0, 14))
        ttk.Label(cfg, text="Seuil présence :").grid(row=0, column=5, padx=(0, 4))
        ttk.Entry(cfg, textvariable=self.threshold_var, width=6).grid(row=0, column=6, padx=(0, 14))
        ttk.Label(cfg, text="Salves (auto/N) :").grid(row=0, column=7, padx=(0, 4))
        ttk.Entry(cfg, textvariable=self.navg_var, width=7).grid(row=0, column=8)

        # --- Contenu : graphe + resultats -------------------------------
        paned = ttk.PanedWindow(outer, orient="horizontal")
        paned.grid(row=3, column=0, sticky="nsew")

        plot_frame = ttk.Frame(paned, padding=(0, 0, 6, 0))
        paned.add(plot_frame, weight=3)
        plot_frame.rowconfigure(0, weight=1)
        plot_frame.columnconfigure(0, weight=1)

        self.figure = Figure(figsize=(8.2, 5.6), dpi=100)
        self.ax_spec = self.figure.add_subplot(211)
        self.ax_video = self.figure.add_subplot(212)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        toolbar_frame = ttk.Frame(plot_frame)
        toolbar_frame.grid(row=1, column=0, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="left", fill="x", expand=True)

        res_frame = ttk.Frame(paned, padding=(6, 0, 0, 0))
        paned.add(res_frame, weight=2)
        res_frame.rowconfigure(0, weight=1)
        res_frame.columnconfigure(0, weight=1)
        self.notebook = ttk.Notebook(res_frame)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.result_text = self._make_text_tab("Analyse")
        self.truth_text = self._make_text_tab("Vérité simulée")

    def _make_text_tab(self, title: str) -> tk.Text:
        frame = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(frame, text=title)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        txt = tk.Text(
            frame,
            wrap="word",
            font=("DejaVu Sans Mono", 9),
            background="#fcfcfc",
            foreground="#1b1b1b",
            relief="flat",
            padx=10,
            pady=8,
            state="disabled",
        )
        scroll = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=scroll.set)
        txt.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        txt.tag_configure("title", font=("DejaVu Sans Mono", 9, "bold"), foreground="#1f4e79")
        txt.tag_configure("ok", font=("DejaVu Sans Mono", 10, "bold"), foreground="#1b7f3a")
        txt.tag_configure("ko", font=("DejaVu Sans Mono", 10, "bold"), foreground="#b03a2e")
        txt.tag_configure("field", foreground="#222222")
        txt.tag_configure("muted", foreground="#666666")
        txt.tag_configure("warn", foreground="#b9770e")
        return txt

    def _set_text(self, widget: tk.Text, blocks: list[tuple[str, str]]) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        first = True
        for line, tag in blocks:
            if not first:
                widget.insert("end", "\n")
            widget.insert("end", line, tag)
            first = False
        widget.insert("end", "\n")
        widget.configure(state="disabled")

    # --------------------------------------------------------------- plot
    def _draw_placeholder(self) -> None:
        self.ax_spec.clear()
        self.ax_video.clear()
        for ax in (self.ax_spec, self.ax_video):
            ax.grid(alpha=0.25)
        self.ax_spec.set_title("Spectre moyenné (dB/Hz) — en attente d'un signal", fontsize=10)
        self.ax_spec.set_ylabel("Densité spectrale (dB/Hz)")
        self.ax_video.set_title("Spectre vidéo (démodulation PM après PLL)", fontsize=10)
        self.ax_video.set_ylabel("Spectre vidéo (dB)")
        self.ax_video.set_xlabel("Fréquence (kHz)")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _draw_analysis(
        self,
        freqs: np.ndarray,
        spectrum_db: np.ndarray,
        result: dict[str, Any],
        truth: dict[str, Any] | None,
        title: str,
        video: dict[str, Any] | None = None,
    ) -> None:
        self.ax_spec.clear()
        self.ax_video.clear()
        freq_khz = freqs / 1e3
        self.ax_spec.plot(
            freq_khz,
            spectrum_db,
            color="#2c3e50",
            lw=0.8,
            zorder=1,
            label="Spectre moyenné",
        )

        # Verite (si simulation) : traits pleins
        if truth is not None:
            present = {
                "carrier": truth["carrier_present"],
                "tm": truth["tm_present"],
                "major": truth["major_present"],
                "minor": truth["minor_present"],
            }
            f_true = {
                "carrier": truth.get("carrier_offset_hz", 0.0),
                "tm": truth.get("tm_subcarrier_hz", 0.0),
                "major": truth.get("major_freq_hz", 0.0),
                "minor": truth.get("minor_freq_hz", 0.0),
            }
            for name in ("carrier", "tm", "major", "minor"):
                if present[name]:
                    self.ax_spec.axvline(
                        f_true[name] / 1e3,
                        color=COLORS[name],
                        ls="-",
                        lw=1.3,
                        alpha=0.75,
                        label=f"{LABELS[name]} (vraie)",
                    )

        # Estimations : traits pointilles
        f_est = {
            "carrier": (result["carrier_present"], result["carrier_offset_hz"]),
            "tm": (result["tm_present"], result.get("tm_subcarrier_hz", 0.0)),
            "major": (result["major_present"], result.get("major_freq_hz", 0.0)),
            "minor": (result["minor_present"], result.get("minor_freq_hz", 0.0)),
        }
        for name in ("carrier", "tm", "major", "minor"):
            is_present, f_hz = f_est[name]
            if is_present:
                self.ax_spec.axvline(
                    f_hz / 1e3,
                    color=COLORS[name],
                    ls=":",
                    lw=1.8,
                    label=f"{LABELS[name]} (estimée)",
                )

        if self.ax_spec.get_legend_handles_labels()[0]:
            self.ax_spec.legend(fontsize=7, ncol=2, loc="upper right", framealpha=0.9)
        self.ax_spec.set_title(title, fontsize=10)
        self.ax_spec.set_ylabel("Densité spectrale (dB/Hz)")
        self.ax_spec.grid(alpha=0.25)

        # --- Spectre video : signal ramene en bande de base + demodulation PM
        if result["carrier_present"] and video is not None:
            vf = video["freqs_hz"] / 1e3
            self.ax_video.plot(
                vf,
                video["psd_db"],
                color="#1f618d",
                lw=0.8,
                label="Spectre vidéo",
            )
            markers = [
                ("tm", result.get("tm_subcarrier_rel_hz", 0.0)),
                ("major", result.get("major_freq_rel_hz", 0.0)),
                ("minor", result.get("minor_freq_rel_hz", 0.0)),
            ]
            marker_freqs: list[float] = []
            for name, f_hz in markers:
                if result.get(f"{name}_present"):
                    marker_freqs.append(float(f_hz))
                    self.ax_video.axvline(
                        f_hz / 1e3,
                        color=COLORS[name],
                        ls="--",
                        lw=1.5,
                        label=f"{LABELS[name]} {f_hz / 1e3:.2f} kHz",
                    )
            max_marker = max(marker_freqs, default=0.0)
            f_plot_max = min(
                float(result["fs_hz"]) / 2.0,
                max(200e3, 1.25 * max_marker),
            )
            self.ax_video.set_xlim(0.0, f_plot_max / 1e3)
            pll_info = video.get("pll", {})
            f_net = pll_info.get("f_network_hz", pll_info.get("f_init_hz", 0.0))
            f_fft = pll_info.get("f_fft_hz", pll_info.get("f_init_hz", 0.0))
            phase0 = pll_info.get("phase_init_deg", 0.0)
            self.ax_video.set_title(
                "Spectre vidéo (après PLL et démodulation PM) — "
                f"réseau {f_net / 1e3:+.2f} kHz → FFT {f_fft / 1e3:+.2f} kHz, "
                f"φ0={phase0:+.2f}° → {pll_info.get('f_final_hz', 0.0) / 1e3:+.2f} kHz "
                f"(2BL={pll_info.get('two_bl_hz', 0.0):.0f} Hz, f_n={pll_info.get('loop_hz', 0.0):.1f} Hz)",
                fontsize=9,
            )
            if self.ax_video.get_legend_handles_labels()[0]:
                self.ax_video.legend(fontsize=7, ncol=2, loc="upper right", framealpha=0.9)
        elif result["carrier_present"]:
            self.ax_video.text(
                0.5,
                0.5,
                "Spectre vidéo indisponible",
                transform=self.ax_video.transAxes,
                ha="center",
                va="center",
                color="#777777",
            )
            self.ax_video.set_title("Spectre vidéo (démodulation PM)", fontsize=9)
        else:
            self.ax_video.text(
                0.5,
                0.5,
                "Aucune porteuse détectée — démodulation PM non appliquée",
                transform=self.ax_video.transAxes,
                ha="center",
                va="center",
                color="#b03a2e",
                fontsize=10,
            )
            self.ax_video.set_xticks([])
            self.ax_video.set_yticks([])
        self.ax_video.set_ylabel("Spectre vidéo (dB)")
        self.ax_video.set_xlabel("Fréquence (kHz)")
        self.ax_video.grid(alpha=0.25)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    # ----------------------------------------------------------- helpers
    def _model_path(self) -> Path:
        txt = self.model_var.get().strip()
        if not txt:
            raise ValueError("Chemin du modèle vide.")
        p = _resolve_path(txt)
        if not p.exists():
            raise FileNotFoundError(f"Modèle introuvable : {txt}")
        return p

    def _threshold(self) -> float:
        try:
            val = float(self.threshold_var.get().replace(",", "."))
        except ValueError as exc:
            raise ValueError("Le seuil de présence doit être un nombre entre 0 et 1.") from exc
        if not (0.0 < val < 1.0):
            raise ValueError("Le seuil de présence doit être strictement entre 0 et 1.")
        return val

    def _two_bl(self) -> float:
        try:
            val = float(self.two_bl_var.get().replace(",", "."))
        except ValueError as exc:
            raise ValueError("La bande de boucle 2BL doit être un nombre en Hz.") from exc
        if val <= 0:
            raise ValueError("La bande de boucle 2BL doit être strictement positive.")
        return val

    def _navg_override(self) -> int | None:
        txt = self.navg_var.get().strip().lower()
        if txt in ("", "auto", "aucun", "none"):
            return None
        try:
            val = int(txt)
        except ValueError as exc:
            raise ValueError("Le nombre de salves doit être un entier positif ou 'auto'.") from exc
        if val < 1:
            raise ValueError("Le nombre de salves doit être au moins 1.")
        return val

    def _get_bundle(self, model_path: Path, device_choice: str) -> tuple[Any, dict[str, Any]]:
        key = (str(model_path), device_choice)
        if self._bundle_key != key or self._bundle is None:
            self._bundle = None
            self._bundle_key = None
            device = None if device_choice == "auto" else device_choice
            self._bundle = load_model(model_path, device=device)
            self._bundle_key = key
        return self._bundle

    def _set_busy(self, busy: bool) -> None:
        self.root.config(cursor="watch" if busy else "")
        self.root.update_idletasks()

    def _after_analysis(
        self,
        freqs: np.ndarray,
        spectrum_db: np.ndarray,
        result: dict[str, Any],
        elapsed: float,
        title: str,
        video: dict[str, Any] | None = None,
        truth_params: dict[str, Any] | None = None,
        truth_seed: int | None = None,
        truth_n_avg: int | None = None,
        truth_fs: float | None = None,
        truth_n_fft: int | None = None,
    ) -> None:
        self.last_result = result
        self.last_video = video if result["carrier_present"] else None
        self._set_text(self.result_text, result_blocks(result))
        if truth_params is not None and truth_seed is not None:
            n_fft = int(truth_n_fft or result["n_fft"])
            n_avg = int(truth_n_avg or result["n_averages"])
            fs = float(truth_fs or result["fs_hz"])
            self.last_truth = (truth_params, truth_seed, n_avg, fs, n_fft)
            self._set_text(
                self.truth_text,
                truth_blocks(truth_params, truth_seed, n_avg, fs, n_fft),
            )
            self.notebook.tab(1, text="Vérité simulée")
        else:
            self.last_truth = None
            self._set_text(
                self.truth_text,
                [("Aucune simulation chargée (analyse d'un fichier réel).", "muted")],
            )
            self.notebook.tab(1, text="Vérité simulée")
        self._draw_analysis(freqs, spectrum_db, result, truth_params, title, video=video)
        self.export_btn.configure(state="normal")
        self.notebook.select(0)
        self.status_var.set(
            f"Analyse terminée en {elapsed:.3f} s — {result.get('device', '-')} — {result['file']}"
        )

    # --------------------------------------------------------- actions
    def open_file_dialog(self) -> None:
        init_dir = ROOT / "data" / "test" / "iq"
        if not init_dir.exists():
            init_dir = ROOT
        path = filedialog.askopenfilename(
            title="Ouvrir un descripteur IQ (JSON) ou un fichier IQ",
            initialdir=str(init_dir),
            filetypes=[
                ("Descripteurs IQ JSON", "*.json"),
                ("Fichiers IQ", "*.iq *.bin *.raw *.dat"),
                ("Tous les fichiers", "*.*"),
            ],
        )
        if path:
            self.analyze_file(Path(path))

    def browse_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Choisir un modèle",
            initialdir=str(ROOT / "models_varfs" if (ROOT / "models_varfs").exists() else ROOT),
            filetypes=[("Modèles PyTorch", "*.pt"), ("Tous les fichiers", "*.*")],
        )
        if path:
            try:
                self.model_var.set(str(Path(path).resolve().relative_to(ROOT)))
            except ValueError:
                self.model_var.set(path)
            self.status_var.set("Modèle sélectionné — il sera chargé à la prochaine analyse.")

    def analyze_file(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            messagebox.showerror("Fichier introuvable", f"Fichier introuvable :\n{p}")
            return
        try:
            threshold = self._threshold()
            n_avg_override = self._navg_override()
            two_bl_hz = self._two_bl()
            model_path = self._model_path()
            device_choice = self.device_var.get()
            if p.suffix.lower() == ".json":
                desc_path = p
            else:
                desc_path = p.with_suffix(".json")
            if not desc_path.exists():
                raise FileNotFoundError(f"Descripteur JSON introuvable : {desc_path}")

            self._set_busy(True)
            self.status_var.set(f"Analyse de {desc_path.name}…")
            t0 = time.perf_counter()
            iq, desc = read_iq(desc_path)
            bundle = self._get_bundle(model_path, device_choice)
            result, spectrum_db, freqs = infer_iq(
                iq,
                desc,
                model_path,
                n_avg=n_avg_override,
                threshold=threshold,
                device=None if device_choice == "auto" else device_choice,
                file_label=str(desc_path),
                model_bundle=bundle,
                two_bl_hz=two_bl_hz,
            )
            video = None
            if result["carrier_present"]:
                video = compute_video_spectrum(
                    iq,
                    float(result["fs_hz"]),
                    float(result["carrier_offset_hz"]),
                    two_bl_hz=two_bl_hz,
                )
            elapsed = time.perf_counter() - t0
            self._after_analysis(
                freqs,
                spectrum_db,
                result,
                elapsed,
                title=f"Fichier : {desc_path.name}",
                video=video,
            )
        except Exception as exc:  # affichage convivial de l'erreur
            self.status_var.set("Erreur lors de l'analyse.")
            messagebox.showerror("Erreur", str(exc))
        finally:
            self._set_busy(False)

    def simulate_and_analyze(self) -> None:
        try:
            threshold = self._threshold()
            navg_override = self._navg_override()
            two_bl_hz = self._two_bl()
            model_path = self._model_path()
            device_choice = self.device_var.get()
            seed_txt = self.seed_var.get().strip()
            if seed_txt:
                try:
                    seed = int(seed_txt)
                except ValueError as exc:
                    raise ValueError("La graine doit être un entier (ou vide = aléatoire).") from exc
            else:
                seed = None
            label = self.case_var.get()
            case = dict(SIM_CHOICES).get(label, None)
            standard = dict(STANDARD_CHOICES).get(self.standard_var.get(), None)

            self._set_busy(True)
            self.status_var.set("Simulation et analyse en cours…")
            t0 = time.perf_counter()
            iq, desc, params, used_seed = simulate_iq(
                case=case, seed=seed, n_avg=navg_override, standard=standard
            )
            bundle = self._get_bundle(model_path, device_choice)
            result, spectrum_db, freqs = infer_iq(
                iq,
                desc,
                model_path,
                n_avg=None,
                threshold=threshold,
                device=None if device_choice == "auto" else device_choice,
                file_label=f"<simulation, graine {used_seed}, cas {params['case']}>",
                model_bundle=bundle,
                two_bl_hz=two_bl_hz,
            )
            video = None
            if result["carrier_present"]:
                video = compute_video_spectrum(
                    iq,
                    float(result["fs_hz"]),
                    float(result["carrier_offset_hz"]),
                    two_bl_hz=two_bl_hz,
                )
            elapsed = time.perf_counter() - t0
            self._after_analysis(
                freqs,
                spectrum_db,
                result,
                elapsed,
                title=f"Simulation — cas {params['case']} — graine {used_seed}",
                video=video,
                truth_params=params,
                truth_seed=used_seed,
                truth_n_avg=int(desc["n_averages"]),
                truth_fs=float(desc["fs_hz"]),
                truth_n_fft=int(desc["n_fft"]),
            )
        except Exception as exc:
            self.status_var.set("Erreur lors de la simulation.")
            messagebox.showerror("Erreur", str(exc))
        finally:
            self._set_busy(False)

    def export_result(self) -> None:
        if self.last_result is None:
            return
        path = filedialog.asksaveasfilename(
            title="Exporter le résultat de l'analyse",
            defaultextension=".json",
            initialfile="resultat_tcr.json",
            filetypes=[("JSON", "*.json"), ("Tous les fichiers", "*.*")],
        )
        if not path:
            return
        payload: dict[str, Any] = dict(self.last_result)
        if self.last_video is not None:
            pll = self.last_video.get("pll", {})
            payload["pll"] = {
                "f_network_hz": pll.get("f_network_hz"),
                "f_fft_hz": pll.get("f_fft_hz"),
                "f_init_hz": pll.get("f_init_hz"),
                "f_final_hz": pll.get("f_final_hz"),
                "phase_init_rad": pll.get("phase_init_rad"),
                "phase_init_deg": pll.get("phase_init_deg"),
                "phase_segment_samples": pll.get("phase_segment_samples"),
                "carrier_amplitude": pll.get("carrier_amplitude"),
                "loop_hz": pll.get("loop_hz"),
                "two_bl_hz": pll.get("two_bl_hz", self.last_result.get("pll_2bl_hz")),
                "damping": pll.get("damping"),
                "skipped_samples": self.last_video.get("skipped_samples"),
            }
            payload["video_markers_hz"] = {
                "tm": self.last_result.get("tm_subcarrier_rel_hz")
                if self.last_result.get("tm_present")
                else None,
                "major": self.last_result.get("major_freq_rel_hz")
                if self.last_result.get("major_present")
                else None,
                "minor": self.last_result.get("minor_freq_rel_hz")
                if self.last_result.get("minor_present")
                else None,
            }
        if self.last_truth is not None:
            params, seed, n_avg, fs, n_fft = self.last_truth
            payload["simulation_truth"] = {
                "seed": int(seed),
                "n_averages": int(n_avg),
                "fs_hz": float(fs),
                "n_fft": int(n_fft),
                **params,
            }
        Path(path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        self.status_var.set(f"Résultat exporté : {path}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GUI d'analyse TCR (fichier IQ ou simulation)")
    p.add_argument("--model", type=Path, default=None, help="modele .pt (defaut : dernier modele)")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--iq", type=Path, default=None, help="descripteur JSON a analyser au demarrage")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    root = tk.Tk()
    app = TcrGui(root, model_path=args.model, device=args.device)
    if args.iq is not None:
        root.after(100, lambda: app.analyze_file(args.iq))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

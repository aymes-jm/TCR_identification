#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Etude de la bande de boucle PLL 2BL pour la chaine de demodulation PM.

La PLL du second ordre utilise un filtre proportionnel-integral de frequence
naturelle f_n = wn/(2*pi) et d'amortissement zeta = 0.707. La bande equivalente
unilaterale vaut B_L = pi*f_n*(zeta + 1/(4*zeta)), d'ou 2*B_L = 2BL. On etudie
les valeurs 2BL = 10, 30, 100, 300, 1000 et 3000 Hz.

Le gain de transfert du residu de phase pour un ton a la frequence f est
|1 - H(j*2*pi*f)| : proche de 1 le ton est intact dans le spectre video,
proche de 0 il est absorbe par la PLL. Le compromis est de choisir 2BL assez
faible pour preserver le ton mineur Intelsat a 35.4 Hz, mais assez large pour
suivre le reliquat de porteuse.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from tcr_pll import (
    PLL_DEFAULT_TWO_BL_HZ,
    PLL_TWO_BL_CHOICES_HZ,
    loop_attenuation_at_frequency,
    two_bl_to_natural_hz,
)

STUDY_TONES_HZ = (
    ("3968", 3968.0),
    ("283.45", 283.45),
    ("35.4", 35.4),
)


def pll_bandwidth_rows() -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for two_bl in PLL_TWO_BL_CHOICES_HZ:
        fn = two_bl_to_natural_hz(two_bl)
        row: dict[str, float] = {
            "two_bl_hz": float(two_bl),
            "fn_hz": float(fn),
        }
        for label, freq in STUDY_TONES_HZ:
            row[f"gain_{label}_hz"] = float(
                loop_attenuation_at_frequency(freq, two_bl)
            )
        # Proxy de poursuite de porteuse : residu d'un desaccord lent a 10 Hz.
        row["residual_gain_10hz"] = float(
            loop_attenuation_at_frequency(10.0, two_bl)
        )
        row["residual_gain_1hz"] = float(
            loop_attenuation_at_frequency(1.0, two_bl)
        )
        rows.append(row)
    return rows


def pll_bandwidth_markdown(rows: list[dict[str, float]] | None = None) -> str:
    if rows is None:
        rows = pll_bandwidth_rows()
    lines = [
        "| 2BL (Hz) | f_n (Hz) | Gain 3968 Hz | Gain 283.45 Hz | Gain 35.4 Hz | Residu 10 Hz |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['two_bl_hz']:.0f} | {r['fn_hz']:.2f} | "
            f"{r['gain_3968_hz']:.4f} | {r['gain_283.45_hz']:.4f} | "
            f"{r['gain_35.4_hz']:.4f} | {r['residual_gain_10hz']:.4f} |"
        )
    return "\n".join(lines)


def write_pll_study(out_dir: str | Path) -> dict[str, Any]:
    """Ecrit pll_2bl_study.json + figure PNG de l'etude dans out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = pll_bandwidth_rows()
    payload = {
        "damping": 0.707,
        "two_bl_choices_hz": [float(v) for v in PLL_TWO_BL_CHOICES_HZ],
        "recommended_two_bl_hz": float(PLL_DEFAULT_TWO_BL_HZ),
        "convention": "2*B_L = 2*pi*f_n*(zeta + 1/(4*zeta)) ; 2BL = 6.664*f_n pour zeta=0.707",
        "rows": rows,
    }
    json_path = out / "pll_2bl_study.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    fig_path = out / "figures" / "fig_pll_2bl_study.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [r["two_bl_hz"] for r in rows]
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        ax.semilogx(xs, [r["gain_35.4_hz"] for r in rows], "o-", label="ton 35.4 Hz")
        ax.semilogx(xs, [r["gain_283.45_hz"] for r in rows], "s-", label="ton 283.45 Hz")
        ax.semilogx(xs, [r["gain_3968_hz"] for r in rows], "^-", label="ton 3968 Hz")
        ax.semilogx(xs, [r["residual_gain_10hz"] for r in rows], "k--", label="residu 10 Hz")
        ax.axvline(PLL_DEFAULT_TWO_BL_HZ, color="C3", ls=":", label="2BL retenu (100 Hz)")
        ax.set_xlabel("Bande de boucle 2BL (Hz)")
        ax.set_ylabel("Gain |1 - H(f)|")
        ax.set_title("Compromis PLL 2BL : conservation des tons mineurs vs poursuite")
        ax.set_ylim(-0.02, 1.15)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)
    except Exception:
        pass
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Etude de la bande de boucle PLL 2BL")
    p.add_argument("--out", type=Path, default=Path("results_varfs"))
    args = p.parse_args(argv)
    payload = write_pll_study(args.out)
    print(pll_bandwidth_markdown(payload["rows"]))
    print(f"\nEtude ecrite dans {args.out / 'pll_2bl_study.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

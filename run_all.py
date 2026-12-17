#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execute les trois etapes du projet : simulation, entrainement, evaluation.

    python run_all.py                  # pipeline complet (1000 + 100 signaux)
    python run_all.py --epochs 100     # autre budget d'entrainement
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tcr_nn import main as nn_main
from tcr_sim import main as sim_main


def main() -> int:
    p = argparse.ArgumentParser(description="Pipeline complet TCR")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--test-seed", type=int, default=2027)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--p-noise", type=float, default=0.10)
    p.add_argument("--fs-min", type=float, default=500_000.0, help="Fs min par signal (Hz)")
    p.add_argument("--fs-max", type=float, default=1_000_000.0, help="Fs max par signal (Hz)")
    p.add_argument("--fs", type=float, default=None, help="Fs fixe (Hz), avec --fixed-fs")
    p.add_argument("--fixed-fs", action="store_true", help="utilise un Fs fixe au lieu de la plage")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    p.add_argument("--skip-generation", action="store_true", help="reutilise data/train et data/test")
    p.add_argument("--skip-train", action="store_true", help="reutilise models/detector.pt")
    p.add_argument("--no-export-iq", action="store_true")
    args = p.parse_args()

    if not args.skip_generation:
        sim_argv = [
            "--out", str(args.data),
            "--n-train", str(args.n_train),
            "--n-test", str(args.n_test),
            "--seed", str(args.seed),
            "--test-seed", str(args.test_seed),
            "--p-noise", str(args.p_noise),
            "--fs-min", str(args.fs_min),
            "--fs-max", str(args.fs_max),
        ]
        if args.fixed_fs or args.fs is not None:
            sim_argv.append("--fixed-fs")
            if args.fs is not None:
                sim_argv += ["--fs", str(args.fs)]
        if not args.no_export_iq:
            sim_argv += ["--export-test-iq", "--iq-dtype", "int16"]
        print("\n=== ETAPE 1 : generation des signaux simules ===", flush=True)
        sim_main(sim_argv)

    if not args.skip_train:
        print("\n=== ETAPE 2 : entrainement du reseau detecteur ===", flush=True)
        nn_main([
            "train",
            "--data", str(args.data / "train"),
            "--out", str(args.models),
            "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--batch-size", str(args.batch_size),
            "--device", args.device,
            "--seed", "0",
        ])

    print("\n=== ETAPE 3 : evaluation et rapport ===", flush=True)
    nn_main([
        "evaluate",
        "--train-data", str(args.data / "train"),
        "--test-data", str(args.data / "test"),
        "--model", str(args.models / "detector.pt"),
        "--out", str(args.results),
        "--device", args.device,
    ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

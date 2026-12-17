#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests unitaires rapides (stdlib unittest).

    python tests/test_tcr.py
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tcr_sim import (  # noqa: E402
    FS_RANGE_HZ,
    INTELSAT_MAJOR_HZ,
    INTELSAT_MINOR_TONES_HZ,
    STANDARDS,
    SimConfig,
    averaged_spectrum,
    corrected_psd_db,
    generate_dataset,
    load_dataset,
    make_sample,
    read_iq,
    sample_params,
    save_dataset,
    synthesize,
    write_iq,
)
from tcr_nn import (  # noqa: E402
    TCRLoss,
    TCRNet,
    TCRSpectrumDataset,
    evaluate_predictions,
    predict_dataset,
)


class TestSimulator(unittest.TestCase):
    def test_parameters_ranges(self) -> None:
        # --- Norme ESA/ECSS : plages historiques -------------------------
        cfg = SimConfig(fixed_n_avg=32, p_noise=0.15, standards=("ESA",))
        rng = np.random.default_rng(0)
        for _ in range(200):
            p = sample_params(rng, cfg)
            self.assertEqual(p["standard"], "ESA")
            self.assertLessEqual(abs(p["carrier_offset_hz"]), 50_000.0)
            if p["tm_present"]:
                self.assertAlmostEqual(
                    p["tm_subcarrier_hz"] - p["carrier_offset_hz"],
                    p["tm_subcarrier_rel_hz"],
                    places=3,
                )
                self.assertGreaterEqual(p["tm_mod_index"], 0.5)
                self.assertLessEqual(p["tm_mod_index"], 1.5)
                self.assertIn(p["tm_symbol_rate"], cfg.symbol_rates)
                self.assertIn(p["tm_encoding"], cfg.tm_encodings)
                self.assertEqual(p["tm_sp"], 1 if p["tm_encoding"] == "SP-L" else 0)
                self.assertLessEqual(
                    abs(p["tm_subcarrier_rel_hz"] / 65536.0 - 1.0), 0.10 + 1e-9
                )
            else:
                self.assertIsNone(p["tm_encoding"])
                self.assertEqual(p["tm_sp"], -1)
            if p["major_present"]:
                self.assertTrue(0.5 <= p["major_mod_index"] <= 1.0)
                self.assertLessEqual(abs(p["major_freq_rel_hz"] / 100e3 - 1.0), 0.10 + 1e-9)
            if p["minor_present"]:
                self.assertTrue(0.2 <= p["minor_mod_index"] <= 0.6)
                self.assertLessEqual(abs(p["minor_freq_rel_hz"] / 20e3 - 1.0), 0.10 + 1e-9)
            self.assertTrue(5.0 <= p["snr_db"] <= 30.0)
            self.assertEqual(p["carrier_present"], p["case"] != "noise")

        # --- Norme Intelsat/COMSAT --------------------------------------
        cfg_i = SimConfig(fixed_n_avg=32, p_noise=0.15, standards=("Intelsat",))
        rng = np.random.default_rng(1)
        for _ in range(300):
            p = sample_params(rng, cfg_i)
            self.assertEqual(p["standard"], "Intelsat")
            self.assertTrue(5.0 <= p["snr_db"] <= 30.0)
            if p["tm_present"]:
                self.assertGreaterEqual(p["tm_subcarrier_rel_hz"], 50_000.0)
                self.assertLessEqual(p["tm_subcarrier_rel_hz"], 80_000.0)
                sr = float(p["tm_symbol_rate"])
                self.assertGreaterEqual(sr, 500.0)
                self.assertLessEqual(sr, p["tm_subcarrier_rel_hz"] / 2.0 + 1e-6)
                if p["major_present"] or p["major_freq_rel_hz"]:
                    pass
                factor = 2.0 if p["tm_encoding"] == "SP-L" else 1.0
                # Le lobe principal ne recouvre ni le ton majeur ni la garde.
                self.assertGreaterEqual(
                    p["tm_subcarrier_rel_hz"] - factor * sr,
                    INTELSAT_MAJOR_HZ + 1000.0 - 1e-6,
                )
                self.assertIn(p["tm_encoding"], cfg.tm_encodings)
            if p["major_present"]:
                self.assertAlmostEqual(p["major_freq_rel_hz"], INTELSAT_MAJOR_HZ, places=6)
            if p["minor_present"]:
                self.assertIn(p["minor_freq_rel_hz"], INTELSAT_MINOR_TONES_HZ)
                idx = INTELSAT_MINOR_TONES_HZ.index(p["minor_freq_rel_hz"])
                self.assertEqual(p["minor_tone_class"], idx)
            else:
                self.assertEqual(p["minor_tone_class"], -1)
            self.assertEqual(p["carrier_present"], p["case"] != "noise")

    def test_dataset_and_roundtrip(self) -> None:
        cfg = SimConfig(fixed_n_avg=16, p_noise=0.2)
        ds = generate_dataset(21, cfg, seed=1, verbose=False, stratified=True)
        self.assertEqual(ds["spectra"].shape, (21, cfg.n_fft))
        self.assertTrue(np.all(np.isfinite(ds["spectra"])))
        self.assertIn("video_spectra", ds)
        self.assertEqual(ds["video_spectra"].shape[:1], (21,))
        self.assertGreater(ds["video_spectra"].shape[1], 100)
        self.assertTrue(np.all(np.isfinite(ds["video_spectra"])))
        lab = ds["labels"]
        self.assertTrue(set(np.asarray(lab["standard"])) <= set(STANDARDS))
        self.assertTrue(np.all(lab["minor_tone_class"][lab["minor_present"] == 0] == -1))
        self.assertEqual(int(lab["carrier_present"].sum()), 17)
        self.assertEqual(int((lab["case"] == "noise").sum()), 4)
        # Les grandeurs des composantes absentes doivent etre NaN.
        absent_tm = lab["tm_present"] == 0
        self.assertTrue(np.all(np.isnan(lab["tm_mod_index"][absent_tm])))
        self.assertTrue(np.all(lab["tm_symbol_rate"][absent_tm] == -1))
        self.assertTrue(np.all(lab["tm_sp"][absent_tm] == -1))
        self.assertTrue(np.all(lab["tm_encoding"][absent_tm] == ""))
        present_tm = lab["tm_present"] == 1
        self.assertTrue(np.all(lab["tm_sp"][present_tm] >= 0))
        self.assertTrue(set(np.asarray(lab["tm_encoding"])[present_tm]) <= {"NRZ-L", "NRZ-M", "SP-L"})
        with tempfile.TemporaryDirectory() as tmp:
            save_dataset(ds, tmp)
            ds2 = load_dataset(tmp)
            np.testing.assert_allclose(ds["spectra"], ds2["spectra"])
            np.testing.assert_allclose(ds["video_spectra"], ds2["video_spectra"])
            self.assertEqual(list(ds2["labels"]["case"]), list(lab["case"]))
            self.assertEqual(list(ds2["labels"]["standard"]), list(lab["standard"]))
            self.assertEqual(
                list(ds2["labels"]["minor_tone_class"]),
                list(lab["minor_tone_class"]),
            )

    def test_iq_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        cfg = SimConfig(fixed_n_avg=16)
        p = sample_params(rng, cfg, force_case="tm+major")
        iq = synthesize(p, cfg, 16 * 64, rng)
        with tempfile.TemporaryDirectory() as tmp:
            for dtype, tol in (("int16", 1e-3), ("float32", 1e-6)):
                stem = Path(tmp) / f"essai_{dtype}"
                write_iq(iq, stem, fs=cfg.fs, dtype=dtype)
                iq2, desc = read_iq(stem.with_suffix(".json"))
                self.assertEqual(desc["n_samples"], len(iq))
                self.assertEqual(desc["sample_rate_hz"], cfg.fs)
                self.assertLess(float(np.max(np.abs(iq - iq2))), tol)

    def test_spectrum_peak(self) -> None:
        cfg = SimConfig(fixed_n_avg=64)
        rng = np.random.default_rng(2)
        p = sample_params(rng, cfg, force_case="carrier")
        p["carrier_offset_hz"] = 12_345.0
        p["snr_db"] = 20.0
        iq = synthesize(p, cfg, 64 * 256, rng)
        spec, freqs = averaged_spectrum(iq, cfg.fs, n_fft=256, n_avg=64)
        peak = freqs[int(np.argmax(spec))]
        self.assertLess(abs(peak - 12_345.0), cfg.fs / 256)
        self.assertGreater(float(np.max(spec) - np.median(spec)), 20.0)

    def test_tm_encodings_differ(self) -> None:
        cfg = SimConfig(fixed_n_avg=16)
        n_samples = 16 * 128
        fs = 1_000_000.0
        base: dict[str, Any] = {
            "case": "tm",
            "carrier_present": True,
            "carrier_offset_hz": 0.0,
            "carrier_phase_rad": 0.0,
            "tm_present": True,
            "tm_mod_index": 1.0,
            "tm_subcarrier_hz": 65_536.0,
            "tm_subcarrier_rel_hz": 65_536.0,
            "tm_phase_rad": 0.0,
            "tm_symbol_rate": 16_384,
            "major_present": False,
            "major_mod_index": math.nan,
            "major_freq_hz": math.nan,
            "major_freq_rel_hz": math.nan,
            "major_phase_rad": 0.0,
            "minor_present": False,
            "minor_mod_index": math.nan,
            "minor_freq_hz": math.nan,
            "minor_freq_rel_hz": math.nan,
            "minor_phase_rad": 0.0,
            "minor_submod": None,
            "snr_db": 300.0,
        }
        sigs = {}
        for code, sp in (("NRZ-L", 0), ("NRZ-M", 0), ("SP-L", 1)):
            p = dict(base, tm_encoding=code, tm_sp=sp)
            sigs[code] = synthesize(p, cfg, n_samples, np.random.default_rng(42), fs=fs)
        self.assertGreater(float(np.max(np.abs(sigs["NRZ-L"] - sigs["NRZ-M"]))), 0.1)
        self.assertGreater(float(np.max(np.abs(sigs["NRZ-L"] - sigs["SP-L"]))), 0.1)
        self.assertGreater(float(np.max(np.abs(sigs["NRZ-M"] - sigs["SP-L"]))), 0.1)

    def test_variable_fs_support(self) -> None:
        cfg = SimConfig(fixed_n_avg=16, p_noise=0.1, fs_range=FS_RANGE_HZ)
        ds = generate_dataset(28, cfg, seed=11, verbose=False, stratified=True)
        fs_vals = np.asarray(ds["labels"]["fs_hz"], dtype=float)
        self.assertEqual(len(fs_vals), 28)
        self.assertTrue(np.all(fs_vals >= FS_RANGE_HZ[0]))
        self.assertTrue(np.all(fs_vals <= FS_RANGE_HZ[1]))
        self.assertGreater(float(np.ptp(fs_vals)), 10_000.0)
        self.assertLessEqual(ds["meta"]["fs_min_hz"], ds["meta"]["fs_max_hz"])
        self.assertTrue(ds["meta"]["fs_variable"])
        # La correction de niveau doit etre nulle a 1 MHz et valoir -3.01 dB a 500 kHz.
        arr = np.zeros((2, 4), dtype=np.float32)
        self.assertAlmostEqual(float(corrected_psd_db(arr, 1_000_000.0)[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(
            float(corrected_psd_db(arr, 500_000.0)[0, 0]), -3.0103, places=3
        )
        # Le dataset normalise les frequences avec le Fs propre a chaque signal.
        tds = TCRSpectrumDataset(ds)
        np.testing.assert_allclose(
            tds.targets["fs"].numpy().astype(float), fs_vals, rtol=1e-6
        )
        self.assertTrue(torch.isfinite(tds.x).all())
        self.assertTrue(torch.isfinite(tds.video_x).all())
        self.assertEqual(tuple(tds.video_x.shape)[1], tds.n_video_bins)
        for key in ("standard", "minor_tone", "rate_cont", "rate_cont_mask"):
            self.assertIn(key, tds.targets)


class TestModel(unittest.TestCase):
    def test_forward_shapes(self) -> None:
        cfg = SimConfig(fixed_n_avg=16, p_noise=0.1)
        ds = generate_dataset(12, cfg, seed=4, verbose=False, stratified=True)
        torch_ds = TCRSpectrumDataset(ds)
        samples = [torch_ds[i] for i in range(4)]
        x = torch.stack([s[0] for s in samples])
        video = torch.stack([s[1]["video"] for s in samples])
        model = TCRNet(n_bins=cfg.n_fft, n_rates=len(torch_ds.symbol_rates))
        out = model(x, video)
        self.assertEqual(tuple(out["presence_logits"].shape), (4, 4))
        self.assertEqual(tuple(out["hm_logits"].shape), (4, 4, cfg.n_fft))
        self.assertEqual(tuple(out["index_logits"].shape), (4, 3))
        self.assertEqual(tuple(out["rate_logits"].shape), (4, 5))
        self.assertEqual(tuple(out["standard_logits"].shape), (4, len(STANDARDS)))
        self.assertEqual(tuple(out["minor_tone_logits"].shape), (4, 3))
        self.assertEqual(tuple(out["rate_cont_logit"].shape), (4,))
        # La branche video est optionnelle (compatibilite ascendante).
        out_no_video = model(x)
        self.assertEqual(tuple(out_no_video["presence_logits"].shape), (4, 4))
        dec = model.decode(out, cfg.fs)
        self.assertEqual(tuple(dec["freq_hz"].shape), (4, 4))
        self.assertEqual(tuple(dec["encoding_prob"].shape), (4,))
        self.assertEqual(tuple(dec["encoding_class"].shape), (4,))
        self.assertEqual(tuple(dec["standard_prob"].shape), (4, len(STANDARDS)))
        self.assertEqual(tuple(dec["minor_tone_prob"].shape), (4, 3))
        self.assertEqual(tuple(dec["rate_hz_cont"].shape), (4,))
        self.assertTrue(torch.isfinite(dec["freq_hz"]).all())
        self.assertTrue((dec["rate_hz_cont"] >= 500.0).all())
        self.assertTrue(((dec["presence_prob"] >= 0) & (dec["presence_prob"] <= 1)).all())
        dec_vec = model.decode(out, torch.full((4,), cfg.fs))
        torch.testing.assert_close(dec["freq_hz"], dec_vec["freq_hz"])

    def test_loss_without_tm_batch(self) -> None:
        """Un lot sans TM ne doit pas produire une perte de debit NaN."""
        model = TCRNet(n_bins=2048)
        out = model(torch.randn(2, 2, 2048))
        target = {
            "presence": torch.zeros(2, 4),
            "freq": torch.zeros(2, 4),
            "freq_mask": torch.zeros(2, 4),
            "index": torch.zeros(2, 3),
            "index_mask": torch.zeros(2, 3),
            "snr": torch.zeros(2),
            "snr_mask": torch.zeros(2),
            "rate": torch.full((2,), -1, dtype=torch.long),
        }
        loss, parts = TCRLoss()(out, target, model)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(parts["rate"], 0.0)
        self.assertEqual(parts["encoding"], 0.0)
        self.assertEqual(parts["standard"], 0.0)
        self.assertEqual(parts["minor_tone"], 0.0)
        self.assertEqual(parts["rate_cont"], 0.0)
        # Masque de codage present mais lot sans TM : perte nulle.
        target["encoding"] = torch.zeros(2)
        target["encoding_mask"] = torch.zeros(2)
        loss2, parts2 = TCRLoss()(out, target, model)
        self.assertTrue(torch.isfinite(loss2))
        self.assertEqual(parts2["encoding"], 0.0)

    def test_evaluate_predictions(self) -> None:
        cfg = SimConfig(fixed_n_avg=16, p_noise=0.2)
        ds = generate_dataset(14, cfg, seed=5, verbose=False, stratified=True)
        torch_ds = TCRSpectrumDataset(ds)
        labels = torch_ds.raw_labels
        n = len(torch_ds)
        # Predictions triviales (constantes) pour verifier que les metriques ne crashent pas.
        pred = {
            "presence_prob": np.full((n, 4), 0.5),
            "freq_hz": np.full((n, 4), 100e3),
            "index": np.full((n, 3), 0.8),
            "snr_db": np.full(n, 15.0),
            "rate_prob": np.full((n, len(torch_ds.symbol_rates)), 1.0 / len(torch_ds.symbol_rates)),
            "rate_class": np.zeros(n, dtype=np.int64),
            "encoding_prob": np.full(n, 0.5),
            "encoding_class": np.zeros(n, dtype=np.int64),
            "standard_prob": np.full((n, len(STANDARDS)), 0.5),
            "standard_class": np.zeros(n, dtype=np.int64),
            "minor_tone_prob": np.full((n, 3), 1.0 / 3.0),
            "minor_tone_class": np.zeros(n, dtype=np.int64),
            "rate_hz_cont": np.full(n, 8000.0),
            "rate_cont_norm": np.full(n, 0.5),
        }
        met = evaluate_predictions(pred, labels, cfg.fs, tuple(torch_ds.symbol_rates))
        self.assertEqual(met["n"], n)
        for name in ("carrier", "tm", "major", "minor"):
            self.assertIn("accuracy", met["presence"][name])
        self.assertIn("all_presence_correct", met["joint"])
        self.assertIn("encoding", met)
        self.assertEqual(met["encoding"]["labels"], ["NRZ", "SP"])
        self.assertIn("encoding_correct", met["joint"])
        self.assertIn("standard", met)
        self.assertEqual(met["standard"]["labels"], list(STANDARDS))
        self.assertIn("minor_tone", met)
        self.assertEqual(met["minor_tone"]["labels"], ["3968", "283.45", "35.4"])
        self.assertIn("rate_cont", met)
        self.assertIn("within_10pct", met["rate_cont"])
        self.assertIn("ESA", met["rate_cont"])
        self.assertIn("Intelsat", met["rate_cont"])
        self.assertIn("ESA", met["per_standard"])
        self.assertIn("Intelsat", met["per_standard"])


class TestInference(unittest.TestCase):
    def test_infer_iq_with_in_memory_model(self) -> None:
        from infer import infer_iq

        cfg = SimConfig(fixed_n_avg=4)
        model = TCRNet(n_bins=cfg.n_fft)
        model.eval()
        checkpoint = {
            "norm": {
                "mean": -60.0,
                "std": 7.0,
                "video_mean": -70.0,
                "video_std": 10.0,
            },
            "n_fft": cfg.n_fft,
            "fs": cfg.fs,
            "symbol_rates": tuple(cfg.symbol_rates),
            "has_encoding": True,
            "has_video": True,
            "has_extended": True,
        }
        rng = np.random.default_rng(0)
        params = sample_params(rng, cfg, force_case="carrier")
        n_samples = 4 * cfg.n_fft
        iq = synthesize(params, cfg, n_samples, rng)
        desc = {
            "sample_rate_hz": cfg.fs,
            "n_fft": cfg.n_fft,
            "n_averages": 4,
            "dtype": "float32",
            "n_samples": n_samples,
        }
        result, spectrum_db, freqs = infer_iq(
            iq,
            desc,
            "modele_test.pt",
            device="cpu",
            file_label="<test>",
            model_bundle=(model, checkpoint),
            two_bl_hz=100.0,
        )
        self.assertEqual(len(spectrum_db), cfg.n_fft)
        self.assertEqual(len(freqs), cfg.n_fft)
        self.assertEqual(result["file"], "<test>")
        self.assertEqual(result["n_averages"], 4)
        self.assertEqual(result["n_fft"], cfg.n_fft)
        for key in (
            "carrier_present",
            "carrier_offset_hz",
            "snr_db",
            "tm_present",
            "major_present",
            "minor_present",
            "tm_symbol_rate",
            "tm_encoding",
            "tm_sp_prob",
            "tm_encoding_probs",
            "codage_tm",
            "frequence_ton_mineur_hz",
            "standard",
            "standard_label",
            "standard_probs",
            "tm_symbol_rate_cont_hz",
            "minor_tone_class",
            "minor_tone_class_label",
            "minor_tone_class_probs",
            "pll_2bl_hz",
            "debit_symbole_tm_continu_hz",
            "norme",
            "bande_boucle_2bl_hz",
        ):
            self.assertIn(key, result)
        self.assertIn(result["standard"], STANDARDS)
        self.assertGreater(result["tm_symbol_rate"], 0)
        if result["standard"] == "Intelsat":
            self.assertEqual(
                result["tm_symbol_rate"], int(round(result["tm_symbol_rate_cont_hz"]))
            )
        else:
            self.assertIn(result["tm_symbol_rate"], cfg.symbol_rates)
        self.assertIn(result["tm_encoding"], ("NRZ", "SP"))
        self.assertTrue(0.0 <= result["tm_sp_prob"] <= 1.0)
        self.assertEqual(result["pll_2bl_hz"], 100.0)
        self.assertEqual(result["codage_tm"], result["tm_encoding"])
        self.assertIn(result["minor_tone_class"], (0, 1, 2))
        self.assertIsNotNone(result["minor_tone_class_label"])

    def test_gui_helpers(self) -> None:
        try:
            import tcr_gui
        except Exception as exc:  # tkinter indisponible
            self.skipTest(f"GUI non importable : {exc}")

        iq1, desc1, params1, seed1 = tcr_gui.simulate_iq(
            case="tm+major", seed=123, n_avg=16
        )
        iq2, desc2, params2, seed2 = tcr_gui.simulate_iq(
            case="tm+major", seed=123, n_avg=16
        )
        self.assertEqual(seed1, seed2)
        self.assertEqual(desc1["n_averages"], 16)
        self.assertEqual(len(iq1), 16 * desc1["n_fft"])
        np.testing.assert_allclose(iq1, iq2)
        self.assertEqual(params1["case"], "tm+major")
        self.assertTrue(params1["carrier_present"])
        self.assertTrue(params1["tm_present"])
        self.assertTrue(params1["major_present"])
        self.assertFalse(params1["minor_present"])
        self.assertIn(params1["standard"], STANDARDS)

        # Simulation Intelsat/COMSAT forcee.
        iq_i, desc_i, params_i, seed_i = tcr_gui.simulate_iq(
            case="tm+major+minor", seed=123, n_avg=16, standard="Intelsat"
        )
        self.assertEqual(params_i["standard"], "Intelsat")
        self.assertAlmostEqual(params_i["major_freq_rel_hz"], INTELSAT_MAJOR_HZ, places=6)
        self.assertIn(params_i["minor_freq_rel_hz"], INTELSAT_MINOR_TONES_HZ)
        self.assertGreaterEqual(params_i["tm_subcarrier_rel_hz"], 60_000.0)
        self.assertLessEqual(params_i["tm_subcarrier_rel_hz"], 80_000.0)
        self.assertEqual(len(iq_i), 16 * desc_i["n_fft"])
        blocks_i = tcr_gui.truth_blocks(
            params_i, seed_i, 16, desc_i["fs_hz"], desc_i["n_fft"]
        )
        truth_i = "\n".join(line for line, _ in blocks_i)
        self.assertIn("Intelsat/COMSAT", truth_i)

        blocks = tcr_gui.truth_blocks(params2, seed2, 16, desc1["fs_hz"], desc1["n_fft"])
        truth_txt = "\n".join(line for line, _ in blocks)
        self.assertIn("PARAMÈTRES VRAIS", truth_txt)
        self.assertIn("TM", truth_txt)

        noise_iq, noise_desc, noise_params, noise_seed = tcr_gui.simulate_iq(
            case="noise", seed=7, n_avg=8
        )
        self.assertEqual(noise_params["case"], "noise")
        self.assertFalse(noise_params["carrier_present"])
        self.assertFalse(noise_params["tm_present"])
        self.assertEqual(len(noise_iq), 8 * noise_desc["n_fft"])

        synthetic = {
            "file": "<test>",
            "device": "cpu",
            "fs_hz": 1e6,
            "n_fft": 256,
            "n_averages": 8,
            "threshold": 0.5,
            "carrier_present": True,
            "carrier_presence_prob": 0.99,
            "carrier_offset_hz": 1234.0,
            "snr_db": 18.5,
            "tm_present": True,
            "tm_presence_prob": 0.98,
            "tm_mod_index": 0.7,
            "tm_subcarrier_rel_hz": 65000.0,
            "tm_subcarrier_hz": 66234.0,
            "tm_symbol_rate": 16384,
            "tm_symbol_rate_prob": 0.9,
            "tm_symbol_rate_probs": {"16384": 0.9},
            "tm_encoding": "SP",
            "tm_sp_prob": 0.87,
            "major_present": False,
            "major_presence_prob": 0.02,
            "minor_present": False,
            "minor_presence_prob": 0.01,
        }
        txt = tcr_gui.result_text(synthetic)
        self.assertIn("PORTEUSE GLOBALE : PRÉSENTE", txt)
        self.assertIn("TÉLÉMÉTRIE (TM) : PRÉSENTE", txt)
        self.assertIn("Codage TM", txt)
        self.assertIn("SP (Manchester)", txt)
        self.assertIn("TON MAJEUR : ABSENT", txt)
        self.assertIn("16 384".replace(" ", ""), txt.replace(" ", ""))


class TestPll(unittest.TestCase):
    def test_pm_demodulate_restores_tone(self) -> None:
        from tcr_pll import pm_demodulate

        fs = 1_000_000.0
        n = 16_384
        t = np.arange(n, dtype=np.float64) / fs
        f_tone = 20_000.0
        amp = 0.7
        bb = np.exp(1j * amp * np.cos(2.0 * math.pi * f_tone * t + 0.3))
        video = pm_demodulate(bb)
        win = np.hanning(n)
        spec = np.abs(np.fft.rfft(video * win))
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        peak = float(freqs[int(np.argmax(spec))])
        self.assertLess(abs(peak - f_tone), 2.0 * fs / n)
        self.assertAlmostEqual(float(np.std(video)), amp / math.sqrt(2.0), delta=0.05)

    def test_pm_demodulate_avoid_cycle_slips_and_1_over_f(self) -> None:
        from tcr_pll import pm_demodulate, video_spectrum

        # Signal PM aux bornes des indices de modulation (deviation < pi), avec
        # des transitions BPSK rapides : les sauts de phase entre echantillons
        # peuvent depasser pi, ce qui faisait deraper np.unwrap par glissements
        # de cycle (remontee 1/f^n pres de 0 Hz dans le spectre video).
        fs = 500_000.0
        n = 65_536
        t = np.arange(n, dtype=np.float64) / fs
        rng = np.random.default_rng(0)
        rs = 32_768.0
        bits = rng.integers(0, 2, int(n * rs / fs) + 4) * 2.0 - 1.0
        data = bits[np.minimum((t * rs).astype(int), len(bits) - 1)]
        phase_true = (
            1.5 * data * np.cos(2.0 * math.pi * 65_536.0 * t + 0.2)
            + 1.0 * np.cos(2.0 * math.pi * 100_000.0 * t + 0.7)
            + 0.6 * np.cos(2.0 * math.pi * 20_000.0 * t + 1.1)
        )
        self.assertLess(float(np.max(np.abs(phase_true))), math.pi)
        bb = np.exp(1j * phase_true)

        video = pm_demodulate(bb)
        tt = np.arange(n, dtype=np.float64)
        dt = tt - tt.mean()
        dp = phase_true - phase_true.mean()
        ref = dp - float(np.dot(dt, dp) / np.dot(dt, dt)) * dt
        self.assertLess(float(np.max(np.abs(video - ref))), 1e-6)

        # La version avec unwrap accumule des glissements de cycle marques.
        old = pm_demodulate(bb, unwrap=True)
        self.assertGreater(float(np.ptp(old)), float(np.ptp(video)) + 2.0 * math.pi)

        freqs, psd_db = video_spectrum(video, fs)
        low = (freqs >= 0.0) & (freqs < 200.0)
        mid = (freqs >= 4000.0) & (freqs < 15_000.0)
        self.assertLess(float(np.mean(psd_db[low])), float(np.mean(psd_db[mid])) + 5.0)

    def test_estimate_residual_carrier_fft(self) -> None:
        from tcr_pll import estimate_residual_carrier

        cfg = SimConfig(fixed_n_avg=64)
        rng = np.random.default_rng(3)
        params = sample_params(rng, cfg, force_case="tm+major+minor")
        params["snr_db"] = 20.0
        fs = 742_000.0
        n_samples = 64 * cfg.n_fft
        iq = synthesize(params, cfg, n_samples, rng, fs=fs)
        f_net = params["carrier_offset_hz"] + 60.0
        est = estimate_residual_carrier(iq, fs, f_net)
        self.assertLess(abs(est["f_refined_hz"] - params["carrier_offset_hz"]), 2.0)
        err = (est["phase_rad"] - params["carrier_phase_rad"] + math.pi) % (
            2.0 * math.pi
        ) - math.pi
        self.assertLess(abs(err), math.radians(2.0))
        self.assertGreater(est["amplitude"], 0.0)

    def test_pll_phase_initialization_reduces_transient(self) -> None:
        from tcr_pll import estimate_residual_carrier, pll_downconvert

        cfg = SimConfig(fixed_n_avg=32)
        rng = np.random.default_rng(12)
        params = sample_params(rng, cfg, force_case="carrier")
        params["snr_db"] = 25.0
        # Phase initiale non nulle pour que le transitoire soit mesurable.
        params["carrier_phase_rad"] = 1.7
        fs = 800_000.0
        iq = synthesize(params, cfg, 32 * cfg.n_fft, rng, fs=fs)
        f_net = params["carrier_offset_hz"] + 45.0
        est = estimate_residual_carrier(iq, fs, f_net)
        bb_old, _ = pll_downconvert(iq, fs, f_net, phi_init_rad=0.0)
        bb_new, info = pll_downconvert(
            iq, fs, est["f_refined_hz"], phi_init_rad=est["phase_rad"]
        )
        old_phase = float(np.mean(np.abs(np.angle(bb_old[:512]))))
        new_phase = float(np.mean(np.abs(np.angle(bb_new[:512]))))
        self.assertLess(new_phase, 0.2 * old_phase)
        self.assertAlmostEqual(info["phase_init_rad"], est["phase_rad"], places=9)

    def test_pll_downconvert_video_spectrum(self) -> None:
        from tcr_pll import compute_video_spectrum

        cfg = SimConfig(fixed_n_avg=32, standards=("ESA",))
        rng = np.random.default_rng(11)
        params = sample_params(
            rng, cfg, force_case="tm+major+minor", force_standard="ESA"
        )
        params["snr_db"] = 25.0
        # Le test du PLL cible le lobe TM de reference NRZ-L.
        params["tm_encoding"] = "NRZ-L"
        params["tm_sp"] = 0
        n_samples = 32 * cfg.n_fft
        iq = synthesize(params, cfg, n_samples, rng)
        f_true = params["carrier_offset_hz"]
        # PLL initialisee avec une estimation volontairement decalee de 80 Hz
        video = compute_video_spectrum(iq, cfg.fs, f_true + 80.0)
        self.assertAlmostEqual(video["pll"]["f_final_hz"], f_true, delta=100.0)
        self.assertAlmostEqual(video["pll"]["f_fft_hz"], f_true, delta=2.0)
        self.assertIn("phase_init_rad", video["pll"])
        self.assertIn("phase_init_deg", video["pll"])
        self.assertLessEqual(video["skipped_samples"], 1024)
        self.assertGreaterEqual(len(video["freqs_hz"]), 2)
        self.assertEqual(len(video["freqs_hz"]), len(video["psd_db"]))
        freqs = video["freqs_hz"]
        psd = video["psd_db"]
        for key in ("major_freq_rel_hz", "minor_freq_rel_hz"):
            f0 = float(params[key])
            mask = (freqs > f0 - 1000.0) & (freqs < f0 + 1000.0)
            self.assertTrue(mask.any())
            peak = float(freqs[mask][int(np.argmax(psd[mask]))])
            self.assertLess(abs(peak - f0), 1000.0)
        # Lobe TM (BPSK sur sous-porteuse) autour de la frequence TM
        f_tm = float(params["tm_subcarrier_rel_hz"])
        lobe = (freqs > f_tm - 5000.0) & (freqs < f_tm + 5000.0)
        baseline = (freqs > 150_000.0) & (freqs < 200_000.0)
        self.assertTrue(lobe.any() and baseline.any())
        self.assertGreater(
            float(np.max(psd[lobe])), float(np.median(psd[baseline])) + 10.0
        )


    def test_two_bl_mapping_and_attenuation(self) -> None:
        from tcr_pll import (
            PLL_DEFAULT_TWO_BL_HZ,
            PLL_TWO_BL_CHOICES_HZ,
            loop_attenuation_at_frequency,
            natural_to_two_bl_hz,
            two_bl_to_natural_hz,
        )

        self.assertEqual(
            tuple(PLL_TWO_BL_CHOICES_HZ), (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
        )
        self.assertEqual(PLL_DEFAULT_TWO_BL_HZ, 100.0)
        for two_bl in PLL_TWO_BL_CHOICES_HZ:
            fn = two_bl_to_natural_hz(two_bl)
            self.assertAlmostEqual(natural_to_two_bl_hz(fn), two_bl, places=6)
        self.assertAlmostEqual(two_bl_to_natural_hz(100.0), 15.0056, places=3)
        # 2BL = 100 Hz preserve tous les tons mineurs Intelsat.
        for f_hz in (35.4, 283.45, 3968.0):
            self.assertGreater(loop_attenuation_at_frequency(f_hz, 100.0), 0.95)
        # 2BL = 3000 Hz absorbe le ton a 35.4 Hz mais preserve 3968 Hz.
        self.assertLess(loop_attenuation_at_frequency(35.4, 3000.0), 0.05)
        self.assertGreater(loop_attenuation_at_frequency(3968.0, 3000.0), 0.95)
        # La poursuite du residu de porteuse s'ameliore avec 2BL.
        self.assertLess(
            loop_attenuation_at_frequency(10.0, 3000.0),
            loop_attenuation_at_frequency(10.0, 100.0),
        )

    def test_pll_downconvert_two_bl_info(self) -> None:
        from tcr_pll import pll_downconvert, two_bl_to_natural_hz

        fs = 800_000.0
        n = 4096
        t = np.arange(n, dtype=np.float64) / fs
        iq = np.exp(1j * (2.0 * math.pi * 1234.0 * t + 0.3))
        bb, info = pll_downconvert(
            iq, fs, 1234.0, phi_init_rad=0.3, two_bl_hz=100.0
        )
        self.assertAlmostEqual(info["two_bl_hz"], 100.0, places=3)
        self.assertAlmostEqual(info["loop_hz"], two_bl_to_natural_hz(100.0), places=6)
        self.assertLess(float(np.max(np.abs(np.angle(bb)))), 1e-2)

    def test_intelsat_minor_tone_resolved_in_video(self) -> None:
        from tcr_features import log_frequency_grid
        from tcr_pll import compute_video_feature

        cfg = SimConfig(fixed_n_avg=64, fs=1_000_000.0, standards=("Intelsat",))
        rng = np.random.default_rng(42)
        params = sample_params(
            rng,
            cfg,
            force_case="tm+major+minor",
            force_standard="Intelsat",
            force_minor_tone_class=2,
        )
        params["snr_db"] = 25.0
        params["tm_encoding"] = "NRZ-L"
        params["tm_sp"] = 0
        params["tm_symbol_rate"] = 4096.0
        params["carrier_offset_hz"] = 12_345.0
        params["major_freq_hz"] = (
            params["carrier_offset_hz"] + params["major_freq_rel_hz"]
        )
        params["minor_freq_hz"] = (
            params["carrier_offset_hz"] + params["minor_freq_rel_hz"]
        )
        params["tm_subcarrier_hz"] = (
            params["carrier_offset_hz"] + params["tm_subcarrier_rel_hz"]
        )
        iq = synthesize(params, cfg, 64 * cfg.n_fft, rng, fs=cfg.fs)
        grid = log_frequency_grid()
        low = (grid >= 20.0) & (grid <= 60.0)

        vid_100, info_100 = compute_video_feature(
            iq, cfg.fs, params["carrier_offset_hz"], two_bl_hz=100.0
        )
        vid_3000, _ = compute_video_feature(
            iq, cfg.fs, params["carrier_offset_hz"], two_bl_hz=3000.0
        )
        self.assertAlmostEqual(info_100["pll"]["two_bl_hz"], 100.0, places=3)
        peak_f_100 = float(grid[low][int(np.argmax(vid_100[low]))])
        self.assertLess(abs(peak_f_100 - 35.4), 10.0)
        base = float(np.median(vid_100[(grid >= 100.0) & (grid <= 200.0)]))
        self.assertGreater(float(np.max(vid_100[low])) - base, 25.0)
        # Avec 2BL=3000 Hz, le ton a 35.4 Hz est fortement absorbe.
        self.assertGreater(
            float(np.max(vid_100[low])) - float(np.max(vid_3000[low])), 15.0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

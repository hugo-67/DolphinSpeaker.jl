"""Synthetic correctness tests, *not* a field-labeled detection benchmark."""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

import ltsa


class LTSAUnitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def demo(self) -> Path:
        """26 s / 96 kHz recording with a 30 Hz tone from 7 to 15 seconds."""
        sr, length_s = 96_000, 26
        t = np.arange(sr * length_s, dtype=np.float64) / sr
        rng = np.random.default_rng(2)
        audio = 0.002 * rng.standard_normal(len(t))
        active = ((t >= 7) & (t < 15)).astype(np.float64)
        audio += active * (0.25 * np.sin(2 * np.pi * 30 * t))
        path = self.root / "synthetic_soundtrap_96k.WAV"
        wavfile.write(path, sr, (audio * 32767).astype(np.int16))
        return path

    def test_correct_profile_taxonomy(self):
        self.assertEqual(ltsa.PROFILES["omura_madagascar"].low_hz, 15)
        self.assertEqual(ltsa.PROFILES["brydes_mariana_hypothesis"].low_hz, 450)

    def test_streaming_fft_identical_chunk_boundaries(self):
        """Changing PCM read boundaries must not drop/duplicate STFT frames."""
        demo = self.demo()
        common = [str(demo), "--profile", "omura_madagascar", "--nfft", "4096",
                  "--hop", "512", "--time-bin", "2", "--fmax", "120", "--no-plots"]
        self.assertEqual(ltsa.main(common + ["--output", str(self.root / "fast"), "--chunk-seconds", "2", "--backend", "cpu"]), 0)
        self.assertEqual(ltsa.main(common + ["--output", str(self.root / "slow"), "--chunk-seconds", "11", "--backend", "cpu"]), 0)
        arrays = []
        for name in ("fast", "slow"):
            npz = next((self.root / name).rglob("page_00000.npz"))
            with np.load(npz) as data:
                arrays.append(data["power_db_per_hz"].copy())
        np.testing.assert_allclose(*arrays, rtol=1e-5, atol=1e-4)
        with (self.root / "fast" / "all_candidates.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertTrue(any(float(row["start_s"]) <= 10 <= float(row["end_s"]) for row in rows))

    def test_resampler_rejects_high_frequency_alias(self):
        """1.5 kHz input cannot become a fake 500 Hz tone after decimation to 2 kHz."""
        sr = 8000
        t = np.arange(8 * sr) / sr
        audio = (0.25 * np.sin(2 * np.pi * 30 * t) + 0.25 * np.sin(2 * np.pi * 1500 * t))
        path = self.root / "alias_test.wav"
        wavfile.write(path, sr, audio.astype(np.float32))
        cmd = ltsa.ffmpeg_command(path, "first", ltsa.soxr_available())
        decoded = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
        samples = np.frombuffer(decoded, dtype="<f4")
        self.assertLessEqual(abs(len(samples) - 8 * ltsa.FS), 3)
        window = samples[3000:13000]
        spec = abs(np.fft.rfft(window * np.hanning(len(window))))
        freqs = np.fft.rfftfreq(len(window), 1 / ltsa.FS)
        amplitude_30hz = max(spec[abs(freqs - 30) < 1])
        amplitude_fake_500hz = max(spec[abs(freqs - 500) < 1])
        self.assertLess(amplitude_fake_500hz, amplitude_30hz / 100)

    def test_below_target_rate_rejected(self):
        path = self.root / "too_low.wav"
        wavfile.write(path, 1000, np.zeros(5000, dtype=np.int16))
        with self.assertRaisesRegex(ValueError, "cannot DECIMATE"):
            ltsa.probe(path)

    def test_500khz_source_downsamples_to_2khz(self):
        """A very high-rate PAM WAV is never interpreted at its native rate."""
        sr, duration = 500_000, 2
        t = np.arange(sr * duration) / sr
        path = self.root / "high_rate_500k.wav"
        wavfile.write(path, sr, (0.05 * np.sin(2 * np.pi * 30 * t)).astype(np.float32))
        raw = subprocess.run(ltsa.ffmpeg_command(path, "first", ltsa.soxr_available()),
                             check=True, stdout=subprocess.PIPE).stdout
        samples = np.frombuffer(raw, dtype="<f4")
        self.assertLessEqual(abs(len(samples) - 2000 * duration), 3)
        self.assertGreater(np.std(samples), 0.02)

    def test_short_file_graceful(self):
        path = self.root / "short.wav"
        wavfile.write(path, 4000, np.zeros(2000, dtype=np.int16))
        self.assertEqual(ltsa.main([str(path), "--output", str(self.root / "out"), "--backend", "cpu", "--no-plots"]), 0)
        self.assertTrue(next((self.root / "out").rglob("summary.json")).exists())

    def test_two_files_parallel_with_png_pages_and_resume(self):
        source = self.demo()
        second = self.root / "second_hydromoth.wav"
        shutil.copyfile(source, second)
        argv = [str(source), str(second), "--output", str(self.root / "multi"),
                "--backend", "cpu", "--workers", "2", "--profile", "omura_madagascar",
                "--nfft", "4096", "--hop", "512", "--time-bin", "2", "--page-minutes", "0.1"]
        self.assertEqual(ltsa.main(argv), 0)
        self.assertEqual(len(list((self.root / "multi").rglob("summary.json"))), 2)
        self.assertGreaterEqual(len(list((self.root / "multi").rglob("page_*.png"))), 4)
        self.assertEqual(ltsa.main(argv), 0)  # completed runs are resumed

    def test_list_profiles_without_input(self):
        self.assertEqual(ltsa.main(["--list-profiles"]), 0)


if __name__ == "__main__":
    unittest.main()

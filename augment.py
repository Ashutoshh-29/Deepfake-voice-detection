"""Audio augmentation helpers used by train_improved.py (numpy / scipy / ffmpeg only).

They make the training audio look more like real-world recordings:
  gain changes, background noise, random silence at the start or end,
  band-limiting (narrow-band phones), MP3 / Opus compression, and SpecAugment masks.
"""
import subprocess

import numpy as np
from scipy.signal import butter, sosfilt

SR = 16000
CODECS = [("libopus", "ogg", [12, 16, 24, 32]), ("libmp3lame", "mp3", [24, 32, 48, 64])]


def random_gain(y, db_range=6.0):
    return y * 10 ** (np.random.uniform(-db_range, db_range) / 20)


def add_noise(y, snr_db_range=(10, 30)):
    snr = np.random.uniform(*snr_db_range)
    noise_power = (np.mean(y ** 2) + 1e-10) / (10 ** (snr / 10))
    return y + np.random.randn(len(y)).astype(np.float32) * np.sqrt(noise_power)


def random_silence_shift(y, max_seconds=1.0):
    """Push the speech right (silence at the start) or left (silence at the end)."""
    n = len(y)
    lead = int(np.random.uniform(0, max_seconds) * SR)
    out = np.random.randn(n).astype(np.float32) * 1e-4      # near-silence, not exact zeros
    if lead == 0:
        return y
    if np.random.rand() < 0.5:
        out[lead:] = y[: n - lead]
    else:
        out[: n - lead] = y[lead:]
    return out


def band_limit(y, low=3500, high=7500):
    """Low-pass filter to imitate narrow-band phone audio and codecs."""
    cutoff = np.random.uniform(low, high)
    sos = butter(6, cutoff, btype="low", fs=SR, output="sos")
    return sosfilt(sos, y).astype(np.float32)


def random_waveform_augment(y):
    if np.random.rand() < 0.8:
        y = random_gain(y)
    if np.random.rand() < 0.5:
        y = add_noise(y)
    if np.random.rand() < 0.5:
        y = random_silence_shift(y)
    if np.random.rand() < 0.25:
        y = band_limit(y)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def spec_augment(spec, max_time=12, max_freq=8, masks=2):
    """SpecAugment: blank random time and frequency bands of a (mels x frames) array."""
    s = spec.copy()
    n_freq, n_time = s.shape
    for _ in range(np.random.randint(1, masks + 1)):
        w = np.random.randint(0, max_freq + 1)
        f0 = np.random.randint(0, max(1, n_freq - w))
        s[f0:f0 + w, :] = 0
        w = np.random.randint(0, max_time + 1)
        t0 = np.random.randint(0, max(1, n_time - w))
        s[:, t0:t0 + w] = 0
    return s


def _pcm16(y):
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


def codec_roundtrip(y, ffmpeg="ffmpeg"):
    """Compress with a random Opus or MP3 bitrate and decode again (needs ffmpeg)."""
    codec, fmt, rates = CODECS[np.random.randint(len(CODECS))]
    bitrate = int(np.random.choice(rates))
    enc = subprocess.run(
        [ffmpeg, "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
         "-c:a", codec, "-b:a", f"{bitrate}k", "-f", fmt, "pipe:1"],
        input=_pcm16(y), capture_output=True, check=True).stdout
    dec = subprocess.run(
        [ffmpeg, "-v", "error", "-i", "pipe:0", "-ar", str(SR), "-ac", "1", "-f", "s16le", "pipe:1"],
        input=enc, capture_output=True, check=True).stdout
    out = np.frombuffer(dec, dtype="<i2").astype(np.float32) / 32768.0
    n = len(y)
    return out[:n] if len(out) >= n else np.pad(out, (0, n - len(out)))

"""Verify defect detection and reconstruction against undamaged programme audio."""

import wave
from pathlib import Path

import numpy as np
from test_synth import check_audio

from enge.restoration import find_pops, learn_noise, reduce_noise, repair_pops
from enge.tape import resample_transfer


def test_pops_over_speech_percussion_and_sustained_music(tmp_path: Path) -> None:
    clean = programme()
    assert not find_pops(clean)
    damaged = clean.copy()
    starts = np.arange(4095, len(clean) - 100, 4096)
    stops = starts + 1 + np.arange(len(starts)) % 4
    for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        damaged[start:stop] += (-1) ** i * 0.6
    damaged.setflags(write=False)
    selections = find_pops(damaged)
    result, review = repair_pops(damaged, selections)
    selected = np.zeros_like(clean, dtype=bool)
    for span in selections:
        selected[span.start : span.stop, span.channel] = True
    np.testing.assert_array_equal(result[~selected], damaged[~selected])
    for channel in range(clean.shape[1]):
        spans = [s for s in selections if s.channel == channel]
        hits = sum(
            any(s.start <= a and s.stop >= b for s in spans)
            for a, b in zip(starts, stops, strict=True)
        )
        missed = len(starts) - hits
        false = sum(not np.any((stops > s.start) & (starts < s.stop)) for s in spans)
        deferred = sum(s.channel == channel for s in review)
        error = np.linalg.norm(result[:, channel] - clean[:, channel])
        initial = np.linalg.norm(damaged[:, channel] - clean[:, channel])
        assert (missed, false, deferred) == (0, 0, 0)
        assert error / initial < 0.01
    split = 8192
    head, _ = repair_pops(damaged, selections, stop_frame=split)
    tail, _ = repair_pops(damaged, selections, start_frame=split)
    check_audio(tmp_path / "pops.wav", np.vstack([head, tail]), result)


def test_hiss_reduction_during_programme(tmp_path: Path) -> None:
    clean = np.pad(programme(), ((12000, 0), (0, 0)))
    clean[12000:12240] *= np.linspace(0, 1, 240)[:, None]
    clean[-240:] *= np.linspace(1, 0, 240)[:, None]
    noise = np.random.default_rng(42).normal(0, 0.004, clean.shape)
    damaged = clean + noise
    profile = learn_noise(damaged, 0, 12000)
    result = reduce_noise(damaged, profile)
    for channel in range(clean.shape[1]):
        active = np.abs(clean[:, channel]) > 0.02
        reference = clean[active, channel]
        repaired = result[active, channel]
        assert np.std(repaired - reference) < 0.8 * np.std(noise[active, channel])
        assert abs(repaired @ reference / (reference @ reference) - 1) < 0.01
    check_audio(tmp_path / "hiss.wav", result, clean, atol=0.02)


def programme() -> np.ndarray:
    # Public-domain LibriVox recording from Keith Ito's LJ Speech Dataset.
    # https://keithito.com/LJ-Speech-Dataset/LJ025-0076.wav
    with wave.open(str(Path(__file__).parent / "data" / "LJ025-0076.wav")) as file:
        rate = file.getframerate()
        file.setpos(rate)
        speech = np.frombuffer(file.readframes(2 * rate), dtype="<i2") / 32768
    frames = np.arange(96000)
    voice = resample_transfer(
        speech[:, None], np.array([0, len(frames)]), np.array([0, len(speech)])
    )
    t = frames / 48000
    beat = t % 0.25
    rng = np.random.default_rng(12)
    drum = np.exp(-beat * 25) * (
        0.22 * np.sin(2 * np.pi * (80 * beat + 1 - np.exp(-beat * 110)))
        + 0.03 * rng.normal(size=len(t)) * np.exp(-beat * 100)
    )
    chord = np.sin(2 * np.pi * t[:, None] * [220, 277.18, 329.63, 440.4]).sum(axis=1)
    return np.column_stack((voice, drum, 0.07 * chord))

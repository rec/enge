"""Time a second of each playable instrument, including simultaneous note-on."""

import platform
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pytest
from test_synth import check_audio
from ufor import modular, synth_trace
from ufor.events import PerformanceEvent, Trigger
from ufor.instrument_trace import TraceAction
from ufor.samples.processing import ModalMode
from ufor.synth import NoiseVoice, SynthInstrumentScore

from enge import (
    additive,
    instruments,
    live,
    noise,
    resonators,
    spectral_voice,
    synth,
    waveguide,
)
from enge.modular import StreamPlayer, render_stream

pytestmark = pytest.mark.release_qualification


def examples() -> Iterator[tuple[str, SynthInstrumentScore]]:
    yield (
        "strike",
        instruments.struck([ModalMode(frequency_hz=220, gain=0.25, decay_seconds=2)]),
    )
    yield "bell", resonators.instrument("bell")
    yield "vector", instruments.vector()
    t = np.arange(4096) * (2 * np.pi * 220 / 48000)
    cycle = np.sin(2 * np.pi * np.arange(256) / 256)
    yield (
        "sample-vector",
        instruments.vector(
            [cycle.tolist(), (cycle**3).tolist()], np.sin(t).tolist(), 220
        ),
    )
    for model in modular.WaveguideModel:
        yield model.value, waveguide.instrument(model)
    yield "drawbars", additive.drawbars()
    for size in (4, 16):
        yield (
            f"additive-{size}",
            additive.instrument(
                {
                    i: additive.Tone(ratio=i, gain=0.3 / i, drift_cents=3)
                    for i in range(1, size + 1)
                }
            ),
        )
    yield "vowel", additive.vowel()
    yield "phase", instruments.phase_distortion()
    yield "stochastic", instruments.stochastic()
    yield (
        "spectral",
        spectral_voice.spectral_instrument(np.sin(t), 220, morph=np.sin(2 * t)),
    )
    yield "scanned", spectral_voice.scanned_instrument()


@pytest.mark.parametrize("voices", [1, 8])
def test_instrument_callbacks(tmp_path: Path, voices: int) -> None:
    block = 256
    frames = 188 * block
    events: list[PerformanceEvent] = [
        Trigger(
            tick=0,
            ordinal=i,
            part="main",
            trigger_id=f"note-{i}",
            key=57 + i,
            pitch_hz=220 * 2 ** (i / 12),
        )
        for i in range(voices)
    ]
    for name, score in examples():
        actions: list[TraceAction] = list(
            synth_trace.prepare(score.body, events, seed=7).actions
        )
        if isinstance(score.body.voices[0], NoiseVoice):
            struck = noise.prepare(score)
            source = noise.PersistentNoise(struck, voices=voices)
            expected = noise.OfflineNoise(struck, "native").advance(actions, 0, frames)
        else:
            prepared = synth.prepare(score)
            # A simultaneous chord submits the initial per-note controls too.
            source = synth.PersistentSynth(prepared, voices=voices, action_capacity=256)
            expected = synth.OfflineSynth(prepared, "native").advance(
                actions, 0, frames
            )
        engine = live.NativeLiveEngine(
            {"lead": source}, block, action_capacity=source.action_capacity
        )
        audio = np.empty_like(expected)
        durations = []
        for start in range(0, frames, block):
            end = start + block
            batch = {"lead": actions if not start else []}
            output = audio[start:end]
            before = perf_counter_ns()
            engine.advance_into(batch, [], start, end, output)
            durations.append(perf_counter_ns() - before)
        faults = engine.modular_faults()
        engine.close()
        assert not faults, (name, faults)
        report(name, voices, block, durations, audio)
        check_audio(tmp_path / f"{name}.wav", audio, expected)


def test_coupled_callbacks(tmp_path: Path) -> None:
    block = 256
    frames = 188 * block
    score = waveguide.coupled_strings(frames)
    player = StreamPlayer(score, 48000, block)
    inputs = {n: np.zeros(frames) for n in score.body.inputs}
    inputs["first"][0] = 1
    expected = render_stream(score, 48000, inputs)
    outputs = {n: np.empty(frames) for n in score.body.outputs}
    durations = []
    for start in range(0, frames, block):
        end = start + block
        samples = {n: v[start:end] for n, v in inputs.items()}
        target = {n: v[start:end] for n, v in outputs.items()}
        before = perf_counter_ns()
        player.advance_into(samples, start, end, target)
        durations.append(perf_counter_ns() - before)
    assert player.fault is None
    audio = np.column_stack(list(outputs.values()))
    report("coupled", 2, block, durations, audio)
    check_audio(
        tmp_path / "coupled.wav",
        audio,
        np.column_stack([expected[n] for n in outputs]),
    )


def report(
    name: str, voices: int, block: int, durations: list[int], audio: np.ndarray
) -> None:
    budget = block * 1e9 / 48000
    misses = sum(t > budget for t in durations)
    level = np.max(np.abs(audio), axis=1)
    peak = np.max(level)
    assert peak > 0, name
    onset = np.argmax(level >= 0.001 * peak)
    print(
        f"{platform.platform()} {name} 48000 Hz voices={voices} frames={block} "
        f"budget={budget / 1e6:.3f} ms median={np.median(durations) / 1e6:.3f} ms "
        f"worst={max(durations) / 1e6:.3f} ms "
        f"missed={misses}/{len(durations)} onset_at_-60dB={onset} samples"
    )

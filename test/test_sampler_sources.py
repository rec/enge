from pathlib import Path

import numpy as np
import pytest
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import ControlChange, PerformanceEvent, Release, Trigger
from ufor.samples.instrument import SampleInstrumentScore

from enge import live, partials, sample_instrument, sampler


def test_frozen_grain_launches_wrap_and_skip_at_capacity(tmp_path: Path) -> None:
    definition = sampler.PreparedGeneratedVoice.model_validate(
        {
            "sample_rate": 48000,
            "reference_pitch_hz": 440,
            "routes": [[1]],
            "generator": {
                "kind": "granular",
                "slice": "sound",
                "density_hz": 750,
                "duration_seconds": 0.002,
            },
            "envelope": {
                "initial": 1,
                "segments": [{"duration": 0, "to": 1}],
                "release": [{"duration": 0, "to": 0}],
            },
        }
    )
    recording = np.linspace(-0.5, 0.5, 71)
    frames = np.arange(48000)
    controls = {
        ("granular", "freeze"): np.where(frames >= 111, 0.5, 0.0),
        ("granular", "position"): np.where(frames >= 499, 0.75, 0.0),
    }
    # A 96-frame grain is still playing when the next launch falls due
    # after 64 frames. The skipped launch must not shift later ones.
    expected = np.zeros(48000)
    for start in range(0, len(expected), 128):
        cursor = min(start, 111) / 2
        offset = 0.75 * len(recording) if start >= 499 else 0
        age = np.arange(min(96, len(expected) - start))
        values = np.interp(
            cursor + offset + age * 0.75,
            np.arange(len(recording)),
            recording,
            period=len(recording),
        )
        expected[start : start + len(age)] = (
            values * np.sin(np.pi * age / 96) ** 2 / np.sqrt(1.5)
        )
    for backend in ("numpy", "native"):
        voice = sampler.GeneratedVoiceRenderer.start(definition, backend)
        actual = np.empty((48000, 1))
        for start, end in ((0, 77), (77, 531), (531, 48000)):
            count = end - start
            actual[start:end] = voice.render(
                count,
                np.full(count, 1.5),
                np.ones(count),
                np.empty((count, 0, 2)),
                None,
                grain_recording=(recording, 24000),
                grain_values={k: v[start:end] for k, v in controls.items()},
                grain_capacity=1,
            )
            voice = sampler.GeneratedVoiceRenderer.model_validate_json(
                voice.model_dump_json()
            )
        check_audio(tmp_path / f"grains-{backend}.wav", actual, expected[:, None])


def check_source(
    tmp_path: Path,
    prepared: sample_instrument.PreparedSampler,
    events: list[PerformanceEvent],
    expected: np.ndarray,
    split: int,
) -> None:
    actions = sample_instrument.prepare_trace(prepared, events, seed=527).actions
    head = [a for a in actions if a.tick < split]
    tail = [a for a in actions if a.tick >= split]
    for backend in ("numpy", "native"):
        player = sample_instrument.OfflineSampler(prepared, backend)
        first = player.advance(list(head), 0, split)
        state = player.snapshot().model_dump_json()
        player = sample_instrument.OfflineSampler(prepared, backend)
        player.restore(sample_instrument.SamplerSnapshot.model_validate_json(state))
        actual = np.vstack([first, player.advance(list(tail), split, 48000)])
        check_audio(tmp_path / f"{backend}.wav", actual, expected, atol=1e-8)
    engine = live.NativeLiveEngine(
        {"source": sample_instrument.PersistentSampler(prepared, voices=2)}, 2048
    )
    output = np.empty_like(expected)
    engine.advance_into({"source": list(head)}, [], 0, split, output[:split])
    checkpoint = engine.snapshot()
    for block in (257, 2048):
        engine.restore(checkpoint)
        for start in range(split, 48000, block):
            end = min(start + block, 48000)
            batch = [a for a in tail if start <= a.tick < end]
            engine.advance_into(
                {"source": list(batch)}, [], start, end, output[start:end]
            )
        check_audio(tmp_path / f"live-{block}.wav", output, expected, atol=1e-8)


@pytest.mark.parametrize("capacity", [1, 2])
def test_grain_limit_and_pedal_freeze_across_notes(
    tmp_path: Path, capacity: int
) -> None:
    recording = np.linspace(-0.4, 0.4, 256)
    raw = sample_score(frames=len(recording)).model_dump(mode="json")
    raw["assets"][0]["audio"]["channels"] = ["mono"]
    body = raw["body"]
    body["maximum_grains"] = capacity
    names = {"pedal": "freeze", "slide": "position"}
    body["settings"]["controls"] = {n: {} for n in names}
    body["slots"] = [
        {
            "name": "cloud",
            "source": {
                "kind": "granular",
                "slice": "slice",
                "duration_seconds": 0.016,
                "density_hz": 46.875,
            },
            "mapping": body["slots"][0]["mapping"],
            "channels": [{"input": "mono", "output": "left", "gain": 1}],
            "envelope": {
                "initial": 1,
                "segments": [{"duration": 0, "to": 1}],
                "release": [{"duration": 0, "to": 0}],
            },
            "bindings": [
                {"kind": "control", "name": n, "control": n, "smoothing": "0"}
                for n in names
            ],
            "modulation": {
                "sources": [
                    {
                        "name": n,
                        "scope": "part" if n == "pedal" else "trigger",
                        "minimum": 0,
                        "maximum": 1,
                    }
                    for n in names
                ],
                "parameters": [
                    {
                        "target": {"name": "granular", "parameter": v},
                        "unit": "ratio",
                        "scope": "voice",
                        "minimum": 0,
                        "maximum": 1,
                        "default": 0,
                    }
                    for v in names.values()
                ],
                "routes": [
                    {
                        "name": n,
                        "target": {"name": "granular", "parameter": v},
                        "source": n,
                        "operation": "add",
                        "unit": "ratio",
                        "points": [
                            {"input": 0, "amount": 0},
                            {"input": 1, "amount": 1},
                        ],
                    }
                    for n, v in names.items()
                ],
            },
        }
    ]
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw), {"asset": recording[:, None]}
    )
    expected = np.zeros((48000, 2))
    # One grain leaves no room for the high launches at 500 and 1524.
    # Both cursors freeze at 800. Each slide affects only new grains.
    for onset, end, pitch in ((0, 1900, 1), (500, 48000, 2)):
        for start in range(onset, end, 1024):
            if capacity == 1 and onset and start < 1900:
                continue
            cursor = min(start, 800) - onset + max(0, start - 1761)
            if onset:
                offset = 64 if start < 1524 else 192
            else:
                offset = 0 if start < 1001 else 128
            age = np.arange(min(768, end - start))
            position = cursor + offset + pitch * age
            expected[start : start + len(age), 0] += (
                recording[position % 256] * np.sin(np.pi * age / 768) ** 2
            )
    check_source(
        tmp_path,
        prepared,
        [
            Trigger(
                tick=0, ordinal=0, part="main", trigger_id="low", key=69, pitch_hz=440
            ),
            Trigger(
                tick=500,
                ordinal=0,
                part="main",
                trigger_id="high",
                key=81,
                pitch_hz=880,
                controls={"slide": 0.25},
            ),
            ControlChange(
                tick=800, ordinal=0, scope="part", part="main", control="pedal", value=1
            ),
            ControlChange(
                tick=1001,
                ordinal=0,
                scope="trigger",
                part="main",
                trigger_id="low",
                control="slide",
                value=0.5,
            ),
            ControlChange(
                tick=1524,
                ordinal=0,
                scope="trigger",
                part="main",
                trigger_id="high",
                control="slide",
                value=0.75,
            ),
            ControlChange(
                tick=1761,
                ordinal=0,
                scope="part",
                part="main",
                control="pedal",
                value=0,
            ),
            Release(tick=1900, ordinal=0, part="main", trigger_id="low"),
        ],
        expected,
        1237,
    )


def test_ringing_body_releases_grain_capacity_before_checkpoint(tmp_path: Path) -> None:
    recording = np.zeros((1024, 1))
    recording[384] = 0.25
    raw = sample_score(frames=len(recording)).model_dump(mode="json")
    raw["assets"][0]["audio"]["channels"] = ["mono"]
    body = raw["body"]
    body["maximum_grains"] = 1
    slot = body["slots"][0]
    slot["source"] = {
        "kind": "granular",
        "slice": slot.pop("slice"),
        "duration_seconds": 0.016,
        "density_hz": 0.5,
    }
    slot["channels"] = [{"input": "mono", "output": "left", "gain": 1}]
    slot["envelope"] = {
        "initial": 1,
        "segments": [{"duration": 0, "to": 1}],
        "release": [{"duration": 0, "to": 0}],
    }
    slot["processing"] = {
        "modal_bank": {"modes": [{"frequency_hz": 440, "gain": 1, "decay_seconds": 1}]}
    }
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw), {"asset": recording}
    )
    # Each strike falls on the maximum of a 768-frame Hann grain.
    # At the checkpoint the first mode is ringing and the second grain
    # has launched but has not reached the strike yet.
    expected = np.zeros((48000, 2))
    for frame in (384, 984):
        time = np.arange(len(expected) - frame) / 48000
        expected[frame:, 0] += 0.25 * np.cos(2 * np.pi * 440 * time) * 0.001**time
    check_source(
        tmp_path,
        prepared,
        [
            Trigger(
                tick=0, ordinal=0, part="main", trigger_id="a", key=69, pitch_hz=440
            ),
            Release(tick=440, ordinal=0, part="main", trigger_id="a"),
            Trigger(
                tick=600, ordinal=0, part="main", trigger_id="b", key=69, pitch_hz=440
            ),
        ],
        expected,
        700,
    )


def test_analyzed_note_round_trips_through_portable_partials(tmp_path: Path) -> None:
    time = np.arange(48000) / 48000
    note = 0.3 * np.cos(2 * np.pi * 333 * time + 0.1 * np.sin(10 * time))
    note += 0.2 * np.exp(-4 * time) * np.sin(2 * np.pi * 879 * time)
    note[1103] += 0.15
    tracks, noise = partials.analyze(note, maximum_partials=2)
    source, residual = partials.sampler_source(tracks, noise, "slice")
    assert len(source.partials) == 2
    assert np.std(residual) < 0.05
    raw = sample_score(frames=len(note)).model_dump(mode="json")
    raw["assets"][0]["audio"]["channels"] = ["mono"]
    body = raw["body"]
    body["slots"] = [
        {
            "name": "bell",
            "source": source.model_dump(mode="json"),
            "mapping": body["slots"][0]["mapping"],
            "channels": [{"input": "mono", "output": "left", "gain": 1}],
        }
    ]
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw), {"asset": residual[:, None]}
    )
    check_source(
        tmp_path,
        prepared,
        [
            Trigger(
                tick=0, ordinal=0, part="main", trigger_id="note", key=69, pitch_hz=440
            )
        ],
        note[:, None] * [1, 0],
        1017,
    )


def test_transpose_keeps_partial_clock_and_one_shot_residual(tmp_path: Path) -> None:
    raw = sample_score(frames=6, native_rate=24000).model_dump(mode="json")
    raw["assets"][0]["audio"]["channels"] = ["mono"]
    body = raw["body"]
    body["slices"][0].update(start_frame=1, end_frame=5)
    body["slots"] = [
        {
            "name": "bell",
            "source": {
                "kind": "partials",
                "frame_rate_hz": 1000,
                "residual_slice": "slice",
                "partials": [
                    {
                        "frequency_hz": 320,
                        "phase_cycles": 0.25,
                        "gain": -0.4,
                        "amplitude": [
                            {"frame": 0, "value": 1},
                            {"frame": 500, "value": 0.25},
                        ],
                    }
                ],
            },
            "mapping": body["slots"][0]["mapping"],
            "channels": [{"input": "mono", "output": "right", "gain": 1}],
        }
    ]
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw),
        {"asset": np.arange(6, dtype=float)[:, None] / 10},
    )
    time = np.arange(48000) / 48000
    note = -0.4 * np.cos(2 * np.pi * 640 * time) * np.maximum(1 - 1.5 * time, 0.25)
    note[:8] += [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.4]
    check_source(
        tmp_path,
        prepared,
        [
            Trigger(
                tick=0, ordinal=0, part="main", trigger_id="note", key=81, pitch_hz=880
            )
        ],
        note[:, None] * [0, 1],
        5,
    )


def test_two_sample_cycle_preserves_alternating_level(tmp_path: Path) -> None:
    raw = sample_score(frames=4).model_dump(mode="json")
    raw["assets"][0]["audio"]["channels"] = ["mono"]
    body = raw["body"]
    body["slices"][0].update(start_frame=1, end_frame=3)
    body["slots"] = [
        {
            "name": "short",
            "source": {"kind": "wavetable", "cycles": ["slice"]},
            "mapping": body["slots"][0]["mapping"],
            "channels": [{"input": "mono", "output": "right", "gain": 1}],
        }
    ]
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw),
        {"asset": np.array([[1.0], [0.25], [-0.25], [1.0]])},
    )
    expected = np.zeros((48000, 2))
    expected[:, 1] = 0.25 * np.cos(2 * np.pi * np.arange(48000) * 440 / 48000)
    check_source(
        tmp_path,
        prepared,
        [
            Trigger(
                tick=0, ordinal=0, part="main", trigger_id="note", key=69, pitch_hz=440
            )
        ],
        expected,
        617,
    )


def test_pressure_scans_only_one_note_of_a_wavetable_chord(tmp_path: Path) -> None:
    raw = sample_score(frames=128).model_dump(mode="json")
    raw["assets"][0]["audio"]["channels"] = ["mono"]
    body = raw["body"]
    body["slices"] = [
        {"name": "a", "asset": "asset", "end_frame": 64},
        {"name": "b", "asset": "asset", "start_frame": 64, "end_frame": 128},
    ]
    body["settings"]["controls"] = {"pressure": {}}
    target = {"name": "wavetable", "parameter": "scan"}
    body["slots"] = [
        {
            "name": "vowel",
            "source": {
                "kind": "wavetable",
                "cycles": ["a", "b"],
                "phase_cycles": 0.125,
                "scan": 0.25,
            },
            "mapping": body["slots"][0]["mapping"],
            "channels": [{"input": "mono", "output": "left", "gain": 1}],
            "bindings": [{"kind": "control", "name": "force", "control": "pressure"}],
            "modulation": {
                "sources": [
                    {"name": "force", "scope": "trigger", "minimum": 0, "maximum": 1}
                ],
                "parameters": [
                    {
                        "target": target,
                        "unit": "ratio",
                        "scope": "voice",
                        "minimum": 0,
                        "maximum": 1,
                        "default": 0.25,
                    }
                ],
                "routes": [
                    {
                        "name": "move",
                        "target": target,
                        "source": "force",
                        "operation": "add",
                        "unit": "ratio",
                        "points": [
                            {"input": 0, "amount": 0},
                            {"input": 1, "amount": 0.75},
                        ],
                    }
                ],
            },
        }
    ]
    phase = 2 * np.pi * np.arange(64) / 64
    # The 30th harmonic is above Nyquist for the upper note.
    audio = np.r_[
        0.4 * np.sin(phase) + 0.1 * np.sin(30 * phase), 0.2 * np.cos(2 * phase)
    ]
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw), {"asset": audio[:, None]}
    )
    frames = np.arange(48000)
    expected = np.zeros((48000, 2))
    # Tune to table knots so cubic interpolation introduces no error.
    for key, hz in ((69, 468.75), (81, 937.5)):
        angle = 2 * np.pi * (0.125 + frames * hz / 48000)
        scan = 0.25 + 0.75 * np.clip((frames - 701) / 240, 0, 1) if key == 69 else 0.25
        first = 0.4 * np.sin(angle)
        if key == 69:
            first += 0.1 * np.sin(30 * angle)
        expected[:, 0] += (1 - scan) * first + scan * 0.2 * np.cos(2 * angle)
    check_source(
        tmp_path,
        prepared,
        [
            Trigger(
                tick=0,
                ordinal=0,
                part="main",
                trigger_id="low",
                key=69,
                pitch_hz=468.75,
            ),
            Trigger(
                tick=0,
                ordinal=1,
                part="main",
                trigger_id="high",
                key=81,
                pitch_hz=937.5,
            ),
            ControlChange(
                tick=701,
                ordinal=0,
                scope="trigger",
                part="main",
                trigger_id="low",
                control="pressure",
                value=1,
            ),
        ],
        expected,
        823,
    )

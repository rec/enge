from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from math import ceil
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from envelfo.random import random_word
from envelfo.runtime import advance_envelfo, initial_envelfo
from test_dynamic_synth import onset
from test_sample_instrument import sample_score
from test_synth import check_audio, score
from ufor import envelfo_random, instrument_trace, synth_trace
from ufor.codec import score_toml
from ufor.control import TempoMap
from ufor.envelfo import (
    LFO,
    EnvelfoOrigin,
    EnvelfoParameter,
    EnvelfoScore,
    ParameterReference,
)
from ufor.events import EnvelfoChange, LFOChange, PerformanceEvent, Release
from ufor.library import Entry, Library
from ufor.samples import instrument, processing, trace
from ufor.synth import SynthInstrumentScore

from enge import live, sample_instrument, synth
from enge.score_library import materialize_instrument


def lfo_settings(scope: str = "voice") -> processing.SoundSettings:
    return processing.SoundSettings.model_validate(
        {
            "envelfos": {
                "envelfo": {
                    "kind": "lfo",
                    "rate": "4",
                    "phase": "1/4",
                    "delay": "1/8",
                    "fade_in": "1/8",
                    "scope": scope,
                }
            },
            "bindings": [
                {"name": "envelfo", "kind": "envelfo", "reference": "envelfo"}
            ],
            "modulation": {
                "sources": [
                    {"name": "envelfo", "scope": scope, "minimum": -1, "maximum": 1}
                ],
                "parameters": [
                    {
                        "target": {"name": "processing", "parameter": "amplitude"},
                        "unit": "ratio",
                        "scope": "voice",
                        "minimum": 0,
                        "maximum": 1,
                        "default": 1,
                    }
                ],
                "routes": [
                    {
                        "name": "tremolo",
                        "source": "envelfo",
                        "target": {"name": "processing", "parameter": "amplitude"},
                        "operation": "multiply",
                        "unit": "ratio",
                        "points": [
                            {"input": -1, "amount": 0.25},
                            {"input": 1, "amount": 1},
                        ],
                    }
                ],
            },
        }
    )


@pytest.mark.parametrize("clock", ["seconds", "beats"])
@pytest.mark.parametrize("release_timing", ["immediate", "voice"])
def test_patch_transforms_share_children_and_match_native_runtime(
    tmp_path: Path, clock: str, release_timing: str
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelope"]["release"][0]["duration"] = "1/16 s"
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": {
                "output": {
                    "kind": "affine",
                    "input": "sum",
                    "scale": 0.25,
                    "offset": 0.5,
                },
                "sum": {"kind": "sum", "inputs": ["shaped", "vib"]},
                "shaped": {"kind": "product", "inputs": ["vib", "env"]},
                "vib": {
                    "kind": "lfo",
                    "shape": "triangle",
                    "rate": "8" if clock == "seconds" else "2",
                    "phase": "1/4",
                    "delay": "1/32" if clock == "seconds" else "1/8",
                    "fade_in": "1/32" if clock == "seconds" else "1/8",
                },
                "env": {
                    "kind": "envelope",
                    "segments": [
                        {
                            "duration": "1/8 s" if clock == "seconds" else "1/2 beats",
                            "to": 1,
                        }
                    ],
                    "release": [
                        {
                            "duration": "1/16 s" if clock == "seconds" else "1/4 beats",
                            "to": 0,
                        }
                    ],
                },
            },
            "outputs": {"level": "output", "same": "output"},
            "clock": clock,
        }
    }
    voice["bindings"][0].update(reference="gesture", output="level")
    if release_timing == "voice":
        voice["minimum_hold_seconds"] = "1/4"
        voice["envelfos"]["gesture"]["outputs"]["envelope"] = "env"
        voice["bindings"].append(
            {
                "name": "envelope",
                "kind": "envelfo",
                "reference": "gesture",
                "output": "envelope",
                "release_timing": "voice",
            }
        )
        voice["modulation"]["sources"].append(
            {"name": "envelope", "scope": "voice", "minimum": 0, "maximum": 1}
        )
    voice["modulation"]["sources"][0]["minimum"] = 0
    voice["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    voice["bindings"].append(
        {"name": "pitch", "kind": "envelfo", "reference": "gesture", "output": "same"}
    )
    voice["modulation"]["sources"].append(
        {"name": "pitch", "scope": "voice", "minimum": 0, "maximum": 1}
    )
    voice["modulation"]["parameters"].append(
        {
            "target": {"name": "processing", "parameter": "tuning_cents"},
            "unit": "cents",
            "scope": "voice",
            "minimum": -100,
            "maximum": 100,
            "default": 0,
        }
    )
    voice["modulation"]["routes"].append(
        {
            "name": "pitch",
            "source": "pitch",
            "target": {"name": "processing", "parameter": "tuning_cents"},
            "unit": "cents",
            "operation": "add",
            "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 0}],
        }
    )
    document = SynthInstrumentScore.model_validate(raw)
    definition = synth.prepare(document)
    tempo = (
        TempoMap.model_validate(
            {
                "points": [
                    {"at_seconds": "0", "bpm": "480", "beat": "0"},
                    {"at_seconds": "1/8", "bpm": "360", "beat": "1"},
                ]
            }
        )
        if clock == "beats"
        else None
    )
    actions = synth_trace.prepare(
        document.body,
        [
            onset(0, pitch=0.1).model_copy(update={"controls": {}}),
            Release(tick=9000, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=7,
    ).actions
    active_end, split = 12000, 6000
    if release_timing == "voice":
        started = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
        actions.append(
            instrument_trace.VoiceRetirement(
                tick=active_end,
                ordinal=99,
                voice_id=started.voice_id,
                action="stop",
                cause="transport_stop",
            )
        )
    # Evaluate the authored tempo and modulation on the normalized interval.
    progress = np.arange(active_end) / active_end
    position = (
        progress
        if clock == "seconds"
        else np.where(progress < 0.5, 2 * progress, 1 + 1.5 * (progress - 0.5))
    )
    vib = (1 - 4 * np.abs(((0.25 + 2 * position) % 1) - 0.5)) * np.clip(
        (position - 0.125) / 0.125, 0, 1
    )
    env = np.minimum(position / 0.5, 1)
    release_position = 0.75 if clock == "seconds" else 1.375
    if release_timing == "immediate":
        env = np.where(
            progress < 0.75,
            env,
            np.maximum(1 - (position - release_position) / 0.25, 0),
        )
    signal = 0.5 + 0.25 * (vib * env + vib)
    # The 0.1 Hz square wave remains positive throughout the active window.
    amplitude = (
        np.clip((1 - progress) / 0.25, 0, 1) if release_timing == "immediate" else 1
    )
    expected = np.zeros((48000, 2))
    expected[:active_end, 0] = signal * amplitude
    for renderer_kind in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(definition, voices=2, tempo_map=tempo)
            if renderer_kind == "persistent"
            else synth.OfflineSynth(definition, renderer_kind, tempo_map=tempo)
        )
        first = renderer.advance([a for a in actions if a.tick < split], 0, split)
        snapshot = renderer.snapshot()
        if renderer_kind != "persistent":
            assert len(snapshot.lfos) == len(snapshot.envelopes) == 1
        continuation = [a for a in actions if a.tick >= split]
        second = renderer.advance(continuation, split, 48000)
        renderer.restore(snapshot)
        np.testing.assert_array_equal(
            renderer.advance(continuation, split, 48000),
            second,
        )
        check_audio(
            tmp_path / f"transforms-{clock}-{renderer_kind}.wav",
            np.vstack((first, second)),
            expected,
        )


@pytest.mark.parametrize("scope", ["part", "instrument"])
def test_patch_lfo_transforms_use_shared_absolute_clocks(
    tmp_path: Path, scope: str
) -> None:
    raw = lfo_score("synth", scope).model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"]["envelfo"] = {
        "kind": "patch",
        "scope": scope,
        "envelfos": {
            "lfo": {"kind": "lfo", "rate": "4", "phase": "1/4"},
            "sum": {"kind": "sum", "inputs": ["lfo", "lfo"]},
            "output": {"kind": "affine", "input": "sum", "scale": 0.25, "offset": 1},
        },
        "outputs": {"level": "output"},
    }
    voice["bindings"][0]["output"] = "level"
    voice["modulation"]["sources"][0].update(minimum=0.5, maximum=1.5)
    voice["modulation"]["parameters"][0]["maximum"] = 1.5
    voice["modulation"]["routes"][0]["points"] = [
        {"input": 0.5, "amount": 0.5},
        {"input": 1.5, "amount": 1.5},
    ]
    document = SynthInstrumentScore.model_validate(raw)
    events = [onset(6000, pitch=0.1).model_copy(update={"controls": {}})]
    actions = synth_trace.prepare(document.body, events, seed=0).actions
    baseline_raw = document.model_dump(mode="json")
    baseline_raw["body"]["voices"][0].update(envelfos={}, bindings=[], modulation={})
    baseline = SynthInstrumentScore.model_validate(baseline_raw)
    baseline_actions = synth_trace.prepare(baseline.body, events, seed=0).actions
    signal = 1 + 0.5 * np.sin(2 * np.pi * (0.25 + 4 * np.arange(48000) / 48000))
    expected = (
        synth.OfflineSynth(synth.prepare(baseline)).advance(baseline_actions, 0, 48000)
        * signal[:, None]
    )
    definition = synth.prepare(document)
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(definition, voices=1)
            if backend == "persistent"
            else synth.OfflineSynth(definition, backend)
        )
        check_audio(
            tmp_path / f"transform-{scope}-{backend}.wav",
            renderer.advance(actions, 0, 48000),
            expected,
        )


def lfo_score(
    kind: str, scope: str = "voice"
) -> SynthInstrumentScore | instrument.SampleInstrumentScore:
    raw = (score() if kind == "synth" else sample_score()).model_dump(mode="json")
    settings = lfo_settings(scope).model_dump(mode="json")
    voice = raw["body"]["voices" if kind == "synth" else "slots"][0]
    owner = raw["body"]["settings"] if kind == "sampler" and scope != "voice" else voice
    owner.update({n: settings[n] for n in ("envelfos", "bindings", "modulation")})
    voice["envelope"] = {
        "segments": [{"duration": "0 s", "to": 1}],
        "release": [{"duration": "1/4 s", "to": 0}],
    }
    if kind == "synth":
        voice["oscillator"]["waveform"] = "square"
        return SynthInstrumentScore.model_validate(raw)
    voice["mapping"].update(pitch_tracking=False, reference_pitch_hz=None)
    return instrument.SampleInstrumentScore.model_validate(raw)


def one_note_trace(
    document: SynthInstrumentScore, end: int, *events: PerformanceEvent
) -> list[instrument_trace.TraceAction]:
    actions = synth_trace.prepare(
        document.body,
        [onset(0, pitch=0.1).model_copy(update={"controls": {}}), *events],
        seed=0,
    ).actions
    voice = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    actions.append(
        instrument_trace.VoiceRetirement(
            tick=end,
            ordinal=0,
            voice_id=voice.voice_id,
            action="stop",
            cause="transport_stop",
        )
    )
    return actions


def tempo_with_pause_and_seek() -> TempoMap:
    return TempoMap.model_validate(
        {
            "points": [
                {"at_seconds": "0", "beat": "0", "bpm": "480"},
                {"at_seconds": "1/16", "beat": "1/2", "bpm": "240"},
                {"at_seconds": "1/8", "beat": "3/4", "bpm": "240", "running": False},
                {"at_seconds": "3/16", "beat": "8", "bpm": "480"},
            ]
        }
    )


def elapsed_beats_with_pause(frames: int) -> np.ndarray:
    seconds = np.arange(frames) / 48000
    return (
        8 * np.minimum(seconds, 1 / 16)
        + 4 * np.clip(seconds - 1 / 16, 0, 1 / 16)
        + 8 * np.maximum(seconds - 3 / 16, 0)
    )


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_beat_envelope_follows_tempo_without_following_transport_seek(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"]["envelfo"] = {
        "kind": "envelope",
        "segments": [{"duration": "2 beats", "to": 1}],
        "clock": "beats",
    }
    voice["modulation"]["sources"][0]["minimum"] = 0
    voice["modulation"]["routes"][0]["points"][0]["input"] = 0
    document = SynthInstrumentScore.model_validate(raw)
    definition = synth.prepare(document)
    clock = TempoMap.model_validate(
        {
            "points": [
                {"at_seconds": "0", "beat": "0", "bpm": "480"},
                {"at_seconds": "1/16", "beat": "1/2", "bpm": "240"},
                {"at_seconds": "1/8", "beat": "3/4", "bpm": "240", "running": False},
                {"at_seconds": "3/16", "beat": "8", "bpm": "480"},
            ]
        }
    )
    actions = synth_trace.prepare(
        document.body,
        [onset(0, pitch=0.1).model_copy(update={"controls": {}})],
        seed=0,
    ).actions
    active_end, split = 12000, 6000
    started = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    stop = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=started.voice_id,
        action="stop",
        cause="transport_stop",
    )
    with pytest.raises(synth.EngineError, match="requires a host tempo map"):
        synth.OfflineSynth(definition, backend)
    with pytest.raises(synth.EngineError, match="requires a host tempo map"):
        synth.PersistentSynth(definition)
    renderer = synth.OfflineSynth(definition, backend, tempo_map=clock)
    first = renderer.advance(actions, 0, split)
    saved = renderer.snapshot()
    second = renderer.advance([stop], split, 48000)
    replay = synth.OfflineSynth(definition, backend, tempo_map=clock)
    replay.restore(synth.SynthSnapshot.model_validate_json(saved.model_dump_json()))
    np.testing.assert_array_equal(replay.advance([stop], split, 48000), second)
    with pytest.raises(synth.EngineError, match="different host tempo map"):
        synth.OfflineSynth(
            definition,
            backend,
            tempo_map=TempoMap.model_validate(
                {"points": [{"at_seconds": "0", "beat": "0", "bpm": "120"}]}
            ),
        ).restore(saved)
    seconds = np.arange(active_end) / 48000
    beats = (
        8 * np.minimum(seconds, 1 / 16)
        + 4 * np.clip(seconds - 1 / 16, 0, 1 / 16)
        + 8 * np.maximum(seconds - 3 / 16, 0)
    )
    expected = np.zeros((48000, 2), dtype=np.float64)
    expected[:active_end, 0] = 0.25 + 0.75 * beats / 2
    check_audio(
        tmp_path / f"beat-envelope-{backend}.wav", np.vstack((first, second)), expected
    )
    persistent = synth.PersistentSynth(definition, voices=2, tempo_map=clock)
    native_first = persistent.advance(actions, 0, split)
    native_snapshot = persistent.snapshot()
    native_second = persistent.advance([stop], split, 48000)
    native_replay = synth.PersistentSynth(definition, voices=2, tempo_map=clock)
    native_replay.restore(native_snapshot)
    np.testing.assert_array_equal(
        native_replay.advance([stop], split, 48000), native_second
    )
    with pytest.raises(ValueError, match="different synth runtime"):
        synth.PersistentSynth(
            definition,
            voices=2,
            tempo_map=TempoMap.model_validate(
                {"points": [{"at_seconds": "0", "beat": "0", "bpm": "120"}]}
            ),
        ).restore(native_snapshot)
    check_audio(
        tmp_path / f"beat-envelope-persistent-{backend}.wav",
        np.vstack((native_first, native_second)),
        expected,
    )


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_beat_stages_follow_tempo_and_stop_across_restore(
    tmp_path: Path, backend: Literal["numpy", "native"], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"]["envelfo"] = {
        "kind": "stages",
        "initial_stage": "attack",
        "stages": [
            {
                "name": "attack",
                "envelfo": {
                    "kind": "envelope",
                    "segments": [{"duration": "1 beat", "to": 1}],
                },
            },
            {
                "name": "sustain",
                "envelfo": {
                    "kind": "envelope",
                    "initial": 1,
                    "polarity": "bipolar",
                    "segments": [{"duration": None}],
                },
            },
        ],
        "transitions": [
            {
                "from": ["attack"],
                "event": "stage.done",
                "action": {"kind": "enter", "stage": "sustain"},
            }
        ],
        "clock": "beats",
    }
    document = SynthInstrumentScore.model_validate(raw)
    clock = tempo_with_pause_and_seek()
    active_end, split = 12000, 6000
    actions = one_note_trace(document, active_end)
    head = [a for a in actions if a.tick < split]
    tail = [a for a in actions if a.tick >= split]
    definition = synth.prepare(document)
    with pytest.raises(synth.EngineError, match="requires a host tempo map"):
        synth.OfflineSynth(definition, backend)
    if backend == "native":

        def unexpected_python_clock(*args: object) -> None:
            pytest.fail("Native offline rendering queried the Python tempo map")

        monkeypatch.setattr(TempoMap, "elapsed_beats", unexpected_python_clock)
        monkeypatch.setattr(TempoMap, "time_for_elapsed_beat", unexpected_python_clock)
    offline = synth.OfflineSynth(definition, backend, tempo_map=clock)
    first = offline.advance(head, 0, split)
    snapshot = offline.snapshot()
    second = offline.advance(tail, split, 48000)
    replay = synth.OfflineSynth(definition, backend, tempo_map=clock)
    replay.restore(snapshot)
    np.testing.assert_array_equal(replay.advance(tail, split, 48000), second)
    beats = elapsed_beats_with_pause(active_end)
    expected = np.zeros((48000, 2))
    expected[:active_end, 0] = 0.625 + 0.375 * np.minimum(beats, 1)
    actual = np.vstack((first, second))
    check_audio(tmp_path / f"beat-stages-{backend}.wav", actual, expected)
    if backend == "native":
        persistent = synth.PersistentSynth(definition, voices=2, tempo_map=clock)
        before = persistent.advance(head, 0, split)
        saved = persistent.snapshot()
        after = persistent.advance(tail, split, 48000)
        resumed = synth.PersistentSynth(definition, voices=2, tempo_map=clock)
        resumed.restore(saved)
        np.testing.assert_array_equal(resumed.advance(tail, split, 48000), after)
        check_audio(
            tmp_path / "beat-stages-persistent.wav",
            np.vstack((before, after)),
            expected,
        )


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_transport_position_cycle_follows_seek_without_crossing_history(
    tmp_path: Path, backend: Literal["numpy", "native"], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    raw["body"]["voices"][0]["envelfos"]["envelfo"] = {
        "kind": "lfo",
        "shape": "triangle",
        "rate": "1/4",
        "reset": "transport",
        "clock": "beats",
        "position_driver": "transport",
    }
    document = SynthInstrumentScore.model_validate(raw)
    clock = TempoMap.model_validate(
        {
            "points": [
                {"at_seconds": "0", "beat": "0", "bpm": "120"},
                {"at_seconds": "1/4", "beat": "1/2", "bpm": "60"},
                {"at_seconds": "1/2", "beat": "3/4", "bpm": "60", "running": False},
                {"at_seconds": "3/4", "beat": "8", "bpm": "120"},
            ]
        }
    )
    actions = synth_trace.prepare(
        document.body,
        [onset(0, pitch=0.1).model_copy(update={"controls": {}})],
        seed=0,
    ).actions
    seconds = np.arange(48000) / 48000
    song_beats = np.where(
        seconds < 0.25,
        2 * seconds,
        np.where(
            seconds < 0.5,
            0.5 + seconds - 0.25,
            np.where(seconds < 0.75, 0.75, 8 + 2 * (seconds - 0.75)),
        ),
    )
    phase = np.remainder(song_beats / 4, 1)
    shape = np.where(phase < 0.5, 4 * phase - 1, 3 - 4 * phase)
    expected = np.zeros((48000, 2))
    expected[:, 0] = 0.625 + 0.375 * shape
    definition = synth.prepare(document)
    if backend == "native":

        def unexpected_python_clock(*args: object) -> None:
            pytest.fail("Native offline rendering queried the Python transport beat")

        monkeypatch.setattr(TempoMap, "beat_at", unexpected_python_clock)
    renderer = synth.OfflineSynth(definition, backend, tempo_map=clock)
    first = renderer.advance(actions, 0, 24000)
    saved = renderer.snapshot()
    second = renderer.advance([], 24000, 48000)
    restored = synth.OfflineSynth(definition, backend, tempo_map=clock)
    restored.restore(saved)
    np.testing.assert_array_equal(restored.advance([], 24000, 48000), second)
    check_audio(
        tmp_path / f"transport-lfo-{backend}.wav",
        np.vstack((first, second)),
        expected,
    )
    persistent = synth.PersistentSynth(definition, voices=2, tempo_map=clock)
    first = persistent.advance(actions, 0, 24000)
    saved = persistent.snapshot()
    second = persistent.advance([], 24000, 48000)
    restored = synth.PersistentSynth(definition, voices=2, tempo_map=clock)
    restored.restore(saved)
    np.testing.assert_array_equal(restored.advance([], 24000, 48000), second)
    check_audio(
        tmp_path / "transport-lfo-persistent.wav",
        np.vstack((first, second)),
        expected,
    )


@pytest.mark.parametrize(
    ("shared_child", "shared_body"),
    [(False, "stages"), (True, "stages"), (True, "lfo"), (True, "envelope")],
)
@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_patch_named_outputs_match_separate_envelfos(
    tmp_path: Path,
    backend: Literal["numpy", "native"],
    shared_child: bool,
    shared_body: str,
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelope"]["release"][0]["duration"] = "1/16 s"
    split, release_frame = 6000, 9000
    stages = {
        "kind": "stages",
        "initial_stage": "attack",
        "stages": [
            {
                "name": "attack",
                "envelfo": {
                    "kind": "envelope",
                    "segments": [{"duration": "1/16 s", "to": 1}],
                },
            },
            {
                "name": "sustain",
                "envelfo": {"kind": "lfo", "rate": "8", "center": 0.8, "depth": 0.2},
            },
            {
                "name": "release",
                "envelfo": {
                    "kind": "envelope",
                    "initial": "current",
                    "segments": [{"duration": "1/16 s", "to": 0}],
                },
            },
        ],
        "transitions": [
            {
                "from": ["attack"],
                "event": "stage.done",
                "action": {"kind": "enter", "stage": "sustain"},
            },
            {
                "from": ["attack", "sustain"],
                "event": "note_off",
                "action": {"kind": "enter", "stage": "release"},
            },
        ],
    }
    vibrato = {"kind": "lfo", "rate": "20"}
    envelope = {"kind": "envelope", "segments": [{"duration": "1/4 s", "to": 1}]}
    child = {"stages": stages, "lfo": vibrato, "envelope": envelope}[shared_body]
    voice["envelfos"] = {"amp": child | {}}
    if not shared_child:
        voice["envelfos"]["vib"] = vibrato | {}
    voice["bindings"] = [
        {"name": "level", "kind": "envelfo", "reference": "amp"},
        {
            "name": "pitch",
            "kind": "envelfo",
            "reference": "amp" if shared_child else "vib",
        },
    ]
    voice["modulation"] = {
        "sources": [
            {
                "name": "level",
                "scope": "voice",
                "minimum": 0 if shared_child and shared_body == "envelope" else -1,
                "maximum": 1,
            },
            {
                "name": "pitch",
                "scope": "voice",
                "minimum": 0 if shared_child and shared_body == "envelope" else -1,
                "maximum": 1,
            },
        ],
        "parameters": [
            {
                "target": {"name": "processing", "parameter": "amplitude"},
                "unit": "ratio",
                "scope": "voice",
                "minimum": 0,
                "maximum": 1,
                "default": 1,
            },
            {
                "target": {"name": "processing", "parameter": "tuning_cents"},
                "unit": "cents",
                "scope": "voice",
                "minimum": -100,
                "maximum": 100,
                "default": 0,
            },
        ],
        "routes": [
            {
                "name": "level",
                "source": "level",
                "target": {"name": "processing", "parameter": "amplitude"},
                "operation": "multiply",
                "unit": "ratio",
                "points": [
                    {
                        "input": 0
                        if shared_child and shared_body == "envelope"
                        else -1,
                        "amount": 0,
                    },
                    {"input": 1, "amount": 1},
                ],
            },
            {
                "name": "pitch",
                "source": "pitch",
                "target": {"name": "processing", "parameter": "tuning_cents"},
                "operation": "add",
                "unit": "cents",
                "points": [
                    {
                        "input": 0
                        if shared_child and shared_body == "envelope"
                        else -1,
                        "amount": -50,
                    },
                    {"input": 1, "amount": 50},
                ],
            },
        ],
    }
    separate = SynthInstrumentScore.model_validate(raw)
    events = [
        onset(0, pitch=0.1).model_copy(update={"controls": {}}),
        Release(tick=release_frame, ordinal=0, part="main", trigger_id="note"),
    ]
    actions = synth_trace.prepare(separate.body, events, seed=0).actions
    expected = synth.OfflineSynth(synth.prepare(separate), backend).advance(
        actions, 0, 48000
    )
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": {"amp": child}
            if shared_child
            else {"amp": stages, "vib": vibrato},
            "outputs": {"level": "amp", "pitch": "amp" if shared_child else "vib"},
        }
    }
    voice["bindings"][0].update(reference="gesture", output="level")
    voice["bindings"][1].update(reference="gesture", output="pitch")
    patch = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(patch)
    patch_actions = synth_trace.prepare(patch.body, events, seed=0).actions
    renderer = synth.OfflineSynth(prepared, backend)
    first_actions = [a for a in patch_actions if a.tick < split]
    second_actions = [a for a in patch_actions if a.tick >= split]
    first = renderer.advance(first_actions, 0, split)
    snapshot = renderer.snapshot()
    if shared_child and shared_body == "lfo":
        assert len(snapshot.lfos) == 1
    else:
        assert len(snapshot.envelopes) == 1
    second = renderer.advance(second_actions, split, 48000)
    restored = synth.OfflineSynth(prepared, backend)
    restored.restore(snapshot)
    np.testing.assert_array_equal(
        restored.advance(second_actions, split, 48000), second
    )
    actual = np.vstack((first, second))
    check_audio(tmp_path / f"patch-{backend}.wav", actual, expected)
    if backend == "numpy":
        live = synth.PersistentSynth(prepared, voices=2)
        first = live.advance(first_actions, 0, split)
        snapshot = live.snapshot()
        second = live.advance(second_actions, split, 48000)
        replay = synth.PersistentSynth(prepared, voices=2)
        replay.restore(snapshot)
        np.testing.assert_array_equal(
            replay.advance(second_actions, split, 48000), second
        )
        check_audio(
            tmp_path / "patch-persistent.wav", np.vstack((first, second)), expected
        )
    command = instrument_trace.EnvelfoObservation(
        tick=3000,
        ordinal=0,
        name="gesture",
        part="main",
        trigger_id="note",
        action="seek",
        position=0.5,
    )
    with pytest.raises(synth.EngineError, match="Patch-level Envelfo commands"):
        synth.OfflineSynth(prepared, backend).advance(
            sorted([*patch_actions, command], key=lambda a: (a.tick, a.ordinal)),
            0,
            48000,
        )
    with pytest.raises(synth.EngineError, match="Patch-level Envelfo commands"):
        synth.PersistentSynth(prepared, voices=2).advance(
            sorted([*patch_actions, command], key=lambda a: (a.tick, a.ordinal)),
            0,
            48000,
        )


@pytest.mark.parametrize(
    ("source_kind", "phase", "first_marker"),
    [
        ("lfo", "0", 6000),
        ("lfo", "1/7", 2572),
        ("staged-marker", "0", 6000),
        ("staged-marker", "1/7", 2572),
        ("staged-done", "0", 12000),
        ("staged-action", "0", 1),
    ],
)
def test_patch_child_event_starts_unexposed_envelope(
    tmp_path: Path, source_kind: str, phase: str, first_marker: int
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    clock = {
        "kind": "lfo",
        "rate": "2",
        "phase": phase,
        "markers": [{"name": "peak", "position": "1/4"}],
    }
    if source_kind == "staged-action":
        clock = {
            "kind": "stages",
            "initial_stage": "waiting",
            "stages": [
                {
                    "name": "waiting",
                    "envelfo": {"kind": "envelope", "segments": [{"duration": None}]},
                }
            ],
            "transitions": [
                {
                    "from": ["waiting"],
                    "event": "note_on",
                    "action": {"kind": "finish"},
                }
            ],
        }
    elif source_kind != "lfo":
        clock = {
            "kind": "stages",
            "initial_stage": "playing",
            "stages": [
                {
                    "name": "playing",
                    "envelfo": clock
                    if source_kind == "staged-marker"
                    else {
                        "kind": "envelope",
                        "segments": [{"duration": "1/4 s", "to": 1}],
                    },
                }
            ],
        }
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": {
                "clock": clock,
                "accent": {
                    "kind": "envelope",
                    "start": "event",
                    "segments": [
                        {"duration": "1/8 s", "to": 1},
                        {"duration": "1/8 s", "to": 0},
                    ],
                },
            },
            "events": [
                {
                    "source": {
                        "staged-done": "clock.stage.done",
                        "staged-action": "clock.done",
                    }.get(source_kind, "clock.peak"),
                    "target": "accent",
                    "action": "start",
                }
            ],
            "outputs": {"value": "accent"},
        }
    }
    voice["envelfos"]["unused"] = voice["envelfos"]["gesture"]
    voice["bindings"] = [
        {"name": "level", "kind": "envelfo", "reference": "gesture", "output": "value"}
    ]
    voice["modulation"] = {
        "sources": [{"name": "level", "scope": "voice", "minimum": 0, "maximum": 1}],
        "parameters": [
            {
                "target": {"name": "processing", "parameter": "amplitude"},
                "unit": "ratio",
                "scope": "voice",
                "minimum": 0,
                "maximum": 1,
                "default": 1,
            }
        ],
        "routes": [
            {
                "name": "accent",
                "source": "level",
                "target": {"name": "processing", "parameter": "amplitude"},
                "operation": "multiply",
                "unit": "ratio",
                "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
            }
        ],
    }
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body, [onset(0, pitch=0.1).model_copy(update={"controls": {}})], seed=0
    ).actions
    offline = synth.OfflineSynth(prepared).advance(actions, 0, 48000)
    assert np.max(np.abs(offline[:first_marker])) == 0
    assert np.max(np.abs(offline[first_marker + 6000 : first_marker + 9000])) > 0.1
    assert np.max(np.abs(offline[first_marker + 23999 : first_marker + 24000])) == 0
    for backend in ("numpy", "native"):
        renderer = synth.OfflineSynth(prepared, backend)
        first = renderer.advance(actions, 0, first_marker)
        snapshot = renderer.snapshot()
        second = renderer.advance([], first_marker, 48000)
        restored = synth.OfflineSynth(prepared, backend)
        restored.restore(snapshot)
        np.testing.assert_array_equal(restored.advance([], first_marker, 48000), second)
        check_audio(
            tmp_path
            / f"patch-events-{source_kind}-{backend}-{phase.replace('/', '-')}.wav",
            np.vstack((first, second)),
            offline,
        )
    live = synth.PersistentSynth(prepared, voices=2)
    first = live.advance(actions, 0, 24000)
    snapshot = live.snapshot()
    second = live.advance([], 24000, 48000)
    restored = synth.PersistentSynth(prepared, voices=2)
    restored.restore(snapshot)
    np.testing.assert_array_equal(restored.advance([], 24000, 48000), second)
    check_audio(
        tmp_path
        / f"patch-events-{source_kind}-persistent-{phase.replace('/', '-')}.wav",
        np.vstack((first, second)),
        offline,
    )


@pytest.mark.parametrize(
    "source_kind,command,divisors,restart,offset,probability,seed,delay,release_frames",
    # Cover source, destination, coincident routes and reset together on the basic
    # schedule. Exercise each non-default delivery profile on both node types.
    [
        (s, c, d, r, 0, 1, 0, "0", 0)
        for s in ("lfo", "stages")
        for c in ("start", "cue")
        for d in ([3], [2, 3])
        for r in (False, True)
    ]
    + [
        (s, c, d, r, o, p, k, t, f)
        for o, p, k, t, f in [
            (1, 1, 0, "0", 0),
            (2, 1, 0, "0", 0),
            (4, 1, 0, "0", 0),
            (1, 0, 0, "0", 0),
            (1, 0.5, 0, "0", 0),
            (1, 0.5, 1, "0", 0),
            (0, 1, 0, "1/40", 0),
            (1, 0.5, 1, "1/19200", 0),
            (0, 1, 0, "1/40", 1200),
        ]
        for s, c, d, r in [
            ("lfo", "start", [3], False),
            ("lfo", "cue", [2, 3], True),
            ("stages", "start", [3], True),
            ("stages", "cue", [2, 3], False),
        ]
        if not f or r
    ],
)
def test_patch_division_is_first_aligned_independent_and_snapshot_safe(
    tmp_path: Path,
    source_kind: str,
    command: str,
    divisors: list[int],
    restart: bool,
    offset: int,
    probability: float,
    seed: int,
    delay: str,
    release_frames: int,
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    clock = {
        "kind": "lfo",
        "rate": "80",
        "markers": [{"name": "pulse", "position": "1/4"}],
    }
    if source_kind == "stages":
        clock = {
            "kind": "stages",
            "initial_stage": "clock",
            "stages": [{"name": "clock", "envelfo": clock}],
        }
    envelope = {
        "kind": "envelope",
        "segments": [
            {"duration": "1/640 s", "to": 1},
            {"duration": "1/640 s", "to": 0},
        ],
    }
    target = envelope | {"start": "event"}
    if command == "cue":
        target = {
            "kind": "stages",
            "initial_stage": "waiting",
            "stages": [
                {
                    "name": "waiting",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 0,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                },
                {"name": "accent", "envelfo": envelope},
            ],
            "transitions": [
                {
                    "from": ["waiting", "accent"],
                    "event": "cue.hit",
                    "action": {"kind": "enter", "stage": "accent"},
                },
                {
                    "from": ["accent"],
                    "event": "stage.done",
                    "action": {"kind": "enter", "stage": "waiting"},
                },
            ],
        }
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": {"clock": clock, "accent": target},
            "outputs": {"value": "accent"},
            "events": [
                {
                    "source": "clock.pulse",
                    "target": "accent",
                    "action": command,
                    "every": d,
                    "offset": offset,
                    "probability": probability,
                    "delay": delay,
                    **({"cue": "hit"} if command == "cue" else {}),
                }
                for d in divisors
            ],
        }
    }
    voice["bindings"] = [
        {"name": "level", "kind": "envelfo", "reference": "gesture", "output": "value"}
    ]
    voice["modulation"]["sources"] = [
        {
            "name": "level",
            "scope": "voice",
            "minimum": -1 if command == "cue" else 0,
            "maximum": 1,
        }
    ]
    route = voice["modulation"]["routes"][0]
    route["source"] = "level"
    minimum = -1 if command == "cue" else 0
    route["points"] = [{"input": minimum, "amount": 0}, {"input": 1, "amount": 1}]
    voice["envelope"]["release"] = [
        {"duration": f"{Fraction(release_frames, 48000)} s", "to": 0}
    ]
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    events = [onset(0, pitch=0.1).model_copy(update={"controls": {}})]
    overlap = not restart and probability == 0.5
    if overlap:
        events.append(
            onset(0, trigger_id="second", pitch=0.1).model_copy(
                update={"controls": {}, "ordinal": 1}
            )
        )
    if restart:
        events.extend(
            [
                Release(tick=1001, ordinal=0, part="main", trigger_id="note"),
                onset(1002, trigger_id="second", pitch=0.1).model_copy(
                    update={"controls": {}}
                ),
            ]
        )
    actions = synth_trace.prepare(document.body, events, seed=seed).actions
    starts = [a for a in actions if isinstance(a, synth_trace.VoiceStart)]
    assert all(
        a.envelfo_key == envelfo_random.stream_key(seed, a.voice_id) for a in starts
    )
    active_end = 4800
    expected = np.zeros((48000, 2))
    for voice in starts:
        activation = voice.tick
        stop = 1001 + release_frames if restart and activation == 0 else active_end
        levels = np.ones(stop - activation)
        if stop < active_end and release_frames:
            levels[-release_frames:] = 1 - np.arange(release_frames) / release_frames
        if command == "cue":
            expected[activation:stop, 0] += 0.5 * levels
        voice_id = voice.voice_id
        states = [
            envelfo_random.stream_key(seed, voice_id)
            ^ envelfo_random.stream_key(
                0,
                f"patch-gesture-accent:{'start' if command == 'start' else 'cue'}-{i}",
            )
            for i in range(len(divisors))
        ]
        for event in range(8):
            start = activation + 150 + event * 600 + Fraction(delay) * 48000
            forward = False
            for i, divisor in enumerate(divisors):
                if event < offset or (event - offset) % divisor:
                    continue
                if probability in (0, 1):
                    forward |= probability == 1
                else:
                    states[i], word = random_word(states[i])
                    forward |= word >> 11 < int(probability * 2**53)
            if start < stop and forward:
                begin = ceil(start)
                end = min(ceil(start + 150), stop)
                position = (np.arange(begin, end) - float(start)) / 75
                pulse = np.minimum(position, 2 - position)
                expected[begin:end, 0] += (
                    pulse
                    * (0.5 if command == "cue" else 1)
                    * levels[begin - activation : end - activation]
                )
    retirements = [
        instrument_trace.VoiceRetirement(
            tick=active_end,
            ordinal=i,
            voice_id=v.voice_id,
            cause="transport_stop",
            action="stop",
        )
        for i, v in enumerate(starts)
        if not restart or v.tick != 0
    ]
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(
                prepared, voices=2 if overlap or release_frames else 1
            )
            if backend == "persistent"
            else synth.OfflineSynth(prepared, backend)
        )
        first = renderer.advance([a for a in actions if a.tick < 1001], 0, 1001)
        snapshot = renderer.snapshot()
        partitions = [(1001, 1002), (1002, 1777), (1777, active_end)]
        second = np.vstack(
            [
                renderer.advance([a for a in actions if s <= a.tick < e], s, e)
                for s, e in partitions
            ]
        )
        renderer.restore(snapshot)
        replay = np.vstack(
            [
                renderer.advance([a for a in actions if s <= a.tick < e], s, e)
                for s, e in [(1001, 1002), (1002, 1553), (1553, active_end)]
            ]
        )
        np.testing.assert_allclose(replay, second, rtol=0, atol=1e-15)
        silence = renderer.advance(retirements, active_end, 48000)
        check_audio(
            tmp_path / f"divided-{source_kind}-{command}-{backend}.wav",
            np.vstack((first, second, silence)),
            expected,
        )
    if overlap or (delay == "1/40" and not restart and release_frames == 0):
        callback = live.NativeLiveEngine(
            {"synth": synth.PersistentSynth(prepared, voices=2)},
            maximum_block_frames=48000,
        )
        actual = np.empty((48000, 2))
        callback.advance_into({"synth": actions}, [], 0, 1001, actual[:1001])
        snapshot = callback.snapshot()
        for start, end in [(1001, 1777), (1777, active_end)]:
            callback.advance_into({"synth": []}, [], start, end, actual[start:end])
        callback.advance_into(
            {"synth": retirements}, [], active_end, 48000, actual[active_end:]
        )
        callback.restore(snapshot)
        replay = np.empty((active_end - 1001, 2))
        callback.advance_into({"synth": []}, [], 1001, active_end, replay)
        np.testing.assert_array_equal(replay, actual[1001:active_end])
        check_audio(
            tmp_path / f"gated-callback-{source_kind}-{command}.wav", actual, expected
        )


@pytest.mark.parametrize(
    ("backend", "delay", "error", "burst"),
    [
        ("numpy", "1", "Delayed Envelfo event capacity exceeded", False),
        ("native", "1", "Delayed Envelfo event capacity exceeded", False),
        ("persistent", "1", "Delayed Envelfo event capacity exceeded", False),
        ("persistent", "1/" + str(10**400), "64-bit domain", False),
        ("persistent", str(10**400), "64-bit domain", False),
        ("numpy", "1/192000", "Envelfo event capacity exceeded", True),
        ("native", "1/192000", "Envelfo event capacity exceeded", True),
        ("persistent", "1/192000", "Envelfo event capacity exceeded", True),
    ],
)
def test_delayed_envelfo_events_report_queue_and_clock_limits(
    backend: str, delay: str, error: str, burst: bool
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"] = {
        "clock": {
            "kind": "lfo",
            "rate": "48000",
            "markers": [{"name": "pulse", "position": "1/4"}],
        },
        "target": {
            "kind": "stages",
            "initial_stage": "waiting",
            "stages": [
                {
                    "name": "waiting",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 0,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                }
            ],
            "transitions": [
                {
                    "from": ["waiting"],
                    "event": "cue.hit",
                    "action": {"kind": "enter", "stage": "waiting"},
                }
            ],
        },
    }
    voice["bindings"] = [
        {"name": n, "kind": "envelfo", "reference": n} for n in ("clock", "target")
    ]
    voice["modulation"] = {
        "sources": [
            {"name": n, "scope": "voice", "minimum": -1, "maximum": 1}
            for n in ("clock", "target")
        ]
    }
    voice["event_connections"] = [
        {
            "source": "clock",
            "port": "pulse",
            "destination": "target",
            "cue": "hit",
            "delay": delay,
        }
    ]
    if burst:
        lfo = voice["envelfos"]["clock"]
        lfo["markers"].append({"name": "tick", "position": "1/2"})
        voice["envelfos"]["clock"] = {
            "kind": "stages",
            "initial_stage": "running",
            "stages": [{"name": "running", "envelfo": lfo}],
        }
        voice["event_connections"][0]["every"] = 2
        voice["event_connections"] *= 4096
    elif delay == "1":
        # Fill the 4096-event delayed queue across 64 pulses.
        voice["event_connections"] *= 64
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body, [onset(0).model_copy(update={"controls": {}})], seed=0
    ).actions
    with pytest.raises(ValueError, match=error):
        renderer = (
            synth.PersistentSynth(prepared, voices=1)
            if backend == "persistent"
            else synth.OfflineSynth(prepared, backend)
        )
        renderer.advance(actions, 0, 3 if burst else 66)


@pytest.mark.parametrize("backend", ["numpy", "native", "persistent"])
def test_synth_rejects_keyless_voice_starts_before_admission(backend: str) -> None:
    document = SynthInstrumentScore.model_validate(lfo_score("synth").model_dump())
    actions = synth_trace.prepare(
        document.body, [onset(0).model_copy(update={"controls": {}})], seed=0
    ).actions
    actions = [
        a.model_copy(update={"key": None})
        if isinstance(a, synth_trace.VoiceStart)
        else a
        for a in actions
    ]
    prepared = synth.prepare(document)
    renderer = (
        synth.PersistentSynth(prepared, voices=1)
        if backend == "persistent"
        else synth.OfflineSynth(prepared, backend)
    )
    with pytest.raises(synth.EngineError, match="require a key"):
        renderer.advance(actions, 0, 1)
    assert not renderer.voices


@pytest.mark.parametrize("reverse_connections", [False, True])
@pytest.mark.parametrize("delay", ["0", "1/96000", "1/64000"])
def test_patch_child_starts_follow_event_time_within_one_sample(
    tmp_path: Path, reverse_connections: bool, delay: str
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    connections = [
        {"source": "late.mark", "target": "accent", "action": "start"},
        {"source": "early.mark", "target": "accent", "action": "start", "delay": delay},
    ]
    if reverse_connections:
        connections.reverse()
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": {
                "early": {
                    "kind": "lfo",
                    "rate": "1",
                    "markers": [{"name": "mark", "position": "1/192000"}],
                },
                "late": {
                    "kind": "stages",
                    "initial_stage": "playing",
                    "stages": [
                        {
                            "name": "playing",
                            "envelfo": {
                                "kind": "envelope",
                                "segments": [{"duration": "1/48000 s", "to": 1}],
                                "markers": [{"name": "mark", "position": "3/4"}],
                            },
                        }
                    ],
                },
                "accent": {
                    "kind": "envelope",
                    "start": "event",
                    "segments": [{"duration": "1/1000 s", "to": 1}],
                },
            },
            "events": connections,
            "outputs": {"value": "accent"},
        }
    }
    voice["bindings"] = [
        {"name": "level", "kind": "envelfo", "reference": "gesture", "output": "value"}
    ]
    voice["modulation"]["sources"] = [
        {"name": "level", "scope": "voice", "minimum": 0, "maximum": 1}
    ]
    voice["modulation"]["routes"][0]["source"] = "level"
    voice["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body, [onset(0, pitch=0.1).model_copy(update={"controls": {}})], seed=0
    ).actions
    active_end = 256
    voice_start = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    stop = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice_start.voice_id,
        cause="transport_stop",
        action="stop",
    )
    reference = synth.OfflineSynth(prepared).advance([*actions, stop], 0, 48000)
    assert reference[0, 0] == 0
    expected = (
        (Fraction(1, 96) + (1 - Fraction(1, 96)) * Fraction(1, 192))
        if delay == "0"
        else Fraction(1, 192)
    )
    assert reference[1, 0] == pytest.approx(float(expected))
    for backend in ("native", "persistent"):
        renderer = (
            synth.OfflineSynth(prepared, "native")
            if backend == "native"
            else synth.PersistentSynth(prepared, voices=2)
        )
        first = renderer.advance(actions, 0, 1)
        snapshot = renderer.snapshot()
        second = renderer.advance([], 1, active_end)
        restored = (
            synth.OfflineSynth(prepared, "native")
            if backend == "native"
            else synth.PersistentSynth(prepared, voices=2)
        )
        restored.restore(snapshot)
        replay = np.vstack(
            [restored.advance([], 1, 53), restored.advance([], 53, active_end)]
        )
        np.testing.assert_allclose(replay, second, rtol=0, atol=1e-15)
        silence = restored.advance([stop], active_end, 48000)
        check_audio(
            tmp_path / f"patch-mixed-start-{backend}-{reverse_connections}.wav",
            np.vstack((first, replay, silence)),
            reference,
        )


@pytest.mark.parametrize(
    ("source_kind", "phase", "first_event"),
    [
        ("lfo", "0", 600),
        ("lfo", "1/7", 258),
        ("staged-marker", "0", 600),
        ("staged-marker", "1/7", 258),
        ("staged-done", "0", 1200),
    ],
)
def test_patch_child_event_cues_child_stages(
    tmp_path: Path, source_kind: str, phase: str, first_event: int
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    clock = {
        "kind": "lfo",
        "rate": "20",
        "phase": phase,
        "markers": [{"name": "peak", "position": "1/4"}],
    }
    if source_kind != "lfo":
        clock = {
            "kind": "stages",
            "initial_stage": "playing",
            "stages": [
                {
                    "name": "playing",
                    "envelfo": clock
                    if source_kind == "staged-marker"
                    else {
                        "kind": "envelope",
                        "segments": [{"duration": "1/40 s", "to": 1}],
                    },
                }
            ],
        }
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": {
                "clock": clock,
                "level": {
                    "kind": "stages",
                    "initial_stage": "waiting",
                    "stages": [
                        {
                            "name": "waiting",
                            "envelfo": {
                                "kind": "envelope",
                                "initial": -1,
                                "polarity": "bipolar",
                                "segments": [{"duration": None}],
                            },
                        },
                        {
                            "name": "bright",
                            "envelfo": {
                                "kind": "envelope",
                                "initial": 1,
                                "polarity": "bipolar",
                                "segments": [{"duration": None}],
                            },
                        },
                    ],
                    "transitions": [
                        {
                            "from": ["waiting"],
                            "event": "cue.brighten",
                            "action": {"kind": "enter", "stage": "bright"},
                        }
                    ],
                },
            },
            "outputs": {"value": "level"},
            "events": [
                {
                    "source": "clock.stage.done"
                    if source_kind == "staged-done"
                    else "clock.peak",
                    "target": "level",
                    "action": "cue",
                    "cue": "brighten",
                }
            ],
        }
    }
    voice["bindings"] = [
        {"name": "level", "kind": "envelfo", "reference": "gesture", "output": "value"}
    ]
    voice["modulation"]["sources"] = [
        {"name": "level", "scope": "voice", "minimum": -1, "maximum": 1}
    ]
    voice["modulation"]["routes"][0]["source"] = "level"
    voice["modulation"]["routes"][0]["points"] = [
        {"input": -1, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body, [onset(0, pitch=0.1).model_copy(update={"controls": {}})], seed=0
    ).actions
    split, active_end = 1600, 4800
    voice_start = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    stop = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice_start.voice_id,
        cause="transport_stop",
        action="stop",
    )
    reference = synth.OfflineSynth(prepared).advance([*actions, stop], 0, 48000)
    assert np.max(np.abs(reference[:first_event])) == 0
    assert reference[first_event, 0] == pytest.approx(1)
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(prepared, voices=2)
            if backend == "persistent"
            else synth.OfflineSynth(prepared, backend)
        )
        first = renderer.advance(actions, 0, split)
        snapshot = renderer.snapshot()
        second = renderer.advance([], split, active_end)
        restored = (
            synth.PersistentSynth(prepared, voices=2)
            if backend == "persistent"
            else synth.OfflineSynth(prepared, backend)
        )
        restored.restore(snapshot)
        replay = np.vstack(
            [
                restored.advance([], split, 2517),
                restored.advance([], 2517, active_end),
            ]
        )
        np.testing.assert_array_equal(replay, second)
        silence = restored.advance([stop], active_end, 48000)
        check_audio(
            tmp_path
            / f"patch-cue-{source_kind}-{backend}-{phase.replace('/', '-')}.wav",
            np.vstack((first, replay, silence)),
            reference,
        )


@pytest.mark.parametrize("stage_first", [False, True])
def test_patch_child_cues_follow_event_time_within_one_sample(
    tmp_path: Path, stage_first: bool
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    stage_position = "1/4" if stage_first else "3/4"
    lfo_position = "3/192000" if stage_first else "1/192000"
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": {
                "staged": {
                    "kind": "stages",
                    "initial_stage": "playing",
                    "stages": [
                        {
                            "name": "playing",
                            "envelfo": {
                                "kind": "envelope",
                                "segments": [{"duration": "1/48000 s", "to": 1}],
                                "markers": [
                                    {"name": "mark", "position": stage_position}
                                ],
                            },
                        }
                    ],
                },
                "cycling": {
                    "kind": "lfo",
                    "rate": "1",
                    "markers": [{"name": "mark", "position": lfo_position}],
                },
                "level": {
                    "kind": "stages",
                    "initial_stage": "waiting",
                    "stages": [
                        {
                            "name": "waiting",
                            "envelfo": {
                                "kind": "envelope",
                                "initial": -1,
                                "polarity": "bipolar",
                                "segments": [{"duration": None}],
                            },
                        },
                        {
                            "name": "bright",
                            "envelfo": {
                                "kind": "envelope",
                                "initial": 1,
                                "polarity": "bipolar",
                                "segments": [{"duration": None}],
                            },
                        },
                        {
                            "name": "dimmed",
                            "envelfo": {
                                "kind": "envelope",
                                "initial": 0,
                                "polarity": "bipolar",
                                "segments": [{"duration": None}],
                            },
                        },
                    ],
                    "transitions": [
                        {
                            "from": ["waiting"],
                            "event": "cue.brighten",
                            "action": {"kind": "enter", "stage": "bright"},
                        },
                        {
                            "from": ["bright"],
                            "event": "cue.dim",
                            "action": {"kind": "enter", "stage": "dimmed"},
                        },
                    ],
                },
            },
            "outputs": {"value": "level"},
            "events": [
                {
                    "source": "staged.mark" if stage_first else "cycling.mark",
                    "target": "level",
                    "action": "cue",
                    "cue": "brighten",
                },
                {
                    "source": "cycling.mark" if stage_first else "staged.mark",
                    "target": "level",
                    "action": "cue",
                    "cue": "dim",
                },
            ],
        }
    }
    voice["bindings"] = [
        {"name": "level", "kind": "envelfo", "reference": "gesture", "output": "value"}
    ]
    voice["modulation"]["sources"] = [
        {"name": "level", "scope": "voice", "minimum": -1, "maximum": 1}
    ]
    voice["modulation"]["routes"][0]["source"] = "level"
    voice["modulation"]["routes"][0]["points"] = [
        {"input": -1, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body, [onset(0, pitch=0.1).model_copy(update={"controls": {}})], seed=0
    ).actions
    active_end = 256
    voice_start = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    stop = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice_start.voice_id,
        cause="transport_stop",
        action="stop",
    )
    reference = synth.OfflineSynth(prepared).advance([*actions, stop], 0, 48000)
    assert reference[0, 0] == 0
    assert reference[1, 0] == 0.5
    for backend in ("native", "persistent"):
        renderer = (
            synth.OfflineSynth(prepared, "native")
            if backend == "native"
            else synth.PersistentSynth(prepared, voices=2)
        )
        first = renderer.advance(actions, 0, 1)
        snapshot = renderer.snapshot()
        second = renderer.advance([], 1, active_end)
        restored = (
            synth.OfflineSynth(prepared, "native")
            if backend == "native"
            else synth.PersistentSynth(prepared, voices=2)
        )
        restored.restore(snapshot)
        replay = np.vstack(
            [restored.advance([], 1, 53), restored.advance([], 53, active_end)]
        )
        np.testing.assert_array_equal(replay, second)
        silence = restored.advance([stop], active_end, 48000)
        check_audio(
            tmp_path / f"patch-cue-order-{backend}-{stage_first}.wav",
            np.vstack((first, replay, silence)),
            reference,
        )


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_beat_lfo_tracks_host_tempo_in_both_offline_backends(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"]["envelfo"] = {
        "kind": "lfo",
        "rate": "1",
        "delay": "1/4",
        "fade_in": "1/4",
        "clock": "beats",
    }
    document = SynthInstrumentScore.model_validate(raw)
    clock = tempo_with_pause_and_seek()
    active_end = 12000
    actions = one_note_trace(document, active_end)
    definition = synth.prepare(document)
    actual = synth.OfflineSynth(definition, backend, tempo_map=clock).advance(
        actions, 0, 48000
    )
    beats = elapsed_beats_with_pause(active_end)
    expected = np.zeros((48000, 2), dtype=np.float64)
    weight = np.clip((beats - 0.25) / 0.25, 0, 1)
    expected[:active_end, 0] = 1 + weight * (
        0.625 + 0.375 * np.sin(2 * np.pi * beats) - 1
    )
    check_audio(tmp_path / f"beat-lfo-{backend}.wav", actual, expected)
    if backend == "numpy":
        native = synth.PersistentSynth(definition, voices=2, tempo_map=clock).advance(
            actions, 0, 48000
        )
        check_audio(tmp_path / "beat-lfo-persistent.wav", native, expected)


def test_persistent_beat_envelope_releases_at_frame_boundary_while_clock_stops(
    tmp_path: Path,
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelope"]["release"] = [{"duration": "1 s", "to": 0}]
    voice["envelfos"]["envelfo"] = {
        "kind": "envelope",
        "initial": 1,
        "segments": [{"duration": "1 beat", "to": 1}],
        "release": [{"duration": "1 beat", "to": 0}],
        "clock": "beats",
    }
    voice["modulation"]["sources"][0]["minimum"] = 0
    voice["modulation"]["routes"][0]["points"][0]["input"] = 0
    document = SynthInstrumentScore.model_validate(raw)
    definition = synth.prepare(document)
    clock = TempoMap.model_validate(
        {
            "points": [
                {"at_seconds": "0", "beat": "0", "bpm": "120"},
                {"at_seconds": "1/2", "beat": "1", "bpm": "120", "running": False},
                {"at_seconds": "3/4", "beat": "8", "bpm": "120"},
            ]
        }
    )
    actions = synth_trace.prepare(
        document.body,
        [
            onset(0, pitch=0.1).model_copy(update={"controls": {}}),
            Release(tick=24000, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    expected = synth.OfflineSynth(definition, tempo_map=clock).advance(
        actions, 0, 48000
    )
    actual = synth.PersistentSynth(definition, voices=2, tempo_map=clock).advance(
        actions, 0, 48000
    )
    check_audio(tmp_path / "beat-envelope-stop-release.wav", actual, expected)


@pytest.mark.parametrize("backend", ["numpy", "native"])
@pytest.mark.parametrize("scope", ["voice", "instrument"])
def test_beat_lfo_pause_preserves_musical_phase(
    tmp_path: Path, backend: Literal["numpy", "native"], scope: str
) -> None:
    raw = lfo_score("synth", scope).model_dump(mode="json")
    raw["body"]["voices"][0]["envelfos"]["envelfo"] = {
        "kind": "lfo",
        "rate": "1",
        "scope": scope,
        "clock": "beats",
    }
    document = SynthInstrumentScore.model_validate(raw)
    clock = TempoMap.model_validate(
        {
            "points": [
                {"at_seconds": "0", "beat": "0", "bpm": "480"},
                {"at_seconds": "1/8", "beat": "1", "bpm": "240"},
            ]
        }
    )
    pause_at, resume_at, active_end = 3000, 6000, 12000
    changes = (
        [
            LFOChange(tick=pause_at, ordinal=0, name="envelfo", action="pause"),
            LFOChange(tick=resume_at, ordinal=0, name="envelfo", action="resume"),
        ]
        if scope == "instrument"
        else [
            EnvelfoChange(
                tick=pause_at,
                ordinal=0,
                name="envelfo",
                part="main",
                trigger_id="note",
                action="pause",
            ),
            EnvelfoChange(
                tick=resume_at,
                ordinal=0,
                name="envelfo",
                part="main",
                trigger_id="note",
                action="resume",
            ),
        ]
    )
    actions = one_note_trace(document, active_end, *changes)
    definition = synth.prepare(document)
    actual = synth.OfflineSynth(definition, backend, tempo_map=clock).advance(
        actions, 0, 48000
    )
    frames = np.arange(active_end)
    beats = (
        8 * np.minimum(frames, pause_at) + 4 * np.maximum(frames - resume_at, 0)
    ) / 48000
    expected = np.zeros((48000, 2), dtype=np.float64)
    expected[:active_end, 0] = 0.625 + 0.375 * np.sin(2 * np.pi * beats)
    check_audio(tmp_path / f"beat-lfo-pause-{backend}-{scope}.wav", actual, expected)
    if backend == "numpy":
        native = synth.PersistentSynth(definition, voices=2, tempo_map=clock)
        tail = [a for a in actions if a.tick >= resume_at]
        first = native.advance([a for a in actions if a.tick < resume_at], 0, resume_at)
        saved = native.snapshot()
        second = native.advance(tail, resume_at, 48000)
        replay = synth.PersistentSynth(definition, voices=2, tempo_map=clock)
        replay.restore(saved)
        np.testing.assert_array_equal(
            replay.advance(tail, resume_at, 48000),
            second,
        )
        check_audio(
            tmp_path / f"beat-lfo-pause-persistent-{scope}.wav",
            np.vstack((first, second)),
            expected,
        )


@pytest.mark.parametrize("body_kind", ["envelope", "stages"])
@pytest.mark.parametrize("kind", ["synth", "sampler"])
def test_trigger_addressed_envelfo_changes_only_matching_voice(
    tmp_path: Path, body_kind: str, kind: str
) -> None:
    raw = lfo_score(kind, "voice").model_dump(mode="json")
    voice = raw["body"]["voices" if kind == "synth" else "slots"][0]
    envelope = {"kind": "envelope", "segments": [{"duration": "1 s", "to": 1}]}
    body = (
        envelope
        if body_kind == "envelope"
        else {
            "kind": "stages",
            "initial_stage": "rise",
            "stages": [{"name": "rise", "envelfo": envelope}],
        }
    )
    voice["envelfos"]["envelfo"] = body
    if body_kind == "envelope":
        modulation = voice["modulation"]
        modulation["sources"][0]["minimum"] = 0
        modulation["routes"][0]["points"][0]["input"] = 0
    document = (
        SynthInstrumentScore.model_validate(raw)
        if kind == "synth"
        else instrument.SampleInstrumentScore.model_validate(raw)
    )
    first = onset(0, pitch=0.1).model_copy(update={"controls": {}})
    second = onset(0, "second", pitch=0.2).model_copy(
        update={"controls": {}, "ordinal": 1}
    )
    changes = [
        EnvelfoChange(
            tick=12000,
            ordinal=0,
            name="envelfo",
            part="main",
            trigger_id="note",
            action="pause",
        ),
        EnvelfoChange(
            tick=24000,
            ordinal=0,
            name="envelfo",
            part="main",
            trigger_id="note",
            action="seek",
            position=0.75,
        ),
        EnvelfoChange(
            tick=36000,
            ordinal=0,
            name="envelfo",
            part="main",
            trigger_id="note",
            action="resume",
        ),
        EnvelfoChange(
            tick=40000,
            ordinal=0,
            name="envelfo",
            part="main",
            trigger_id="note",
            action="shift",
            offset=-0.5,
        ),
    ]
    definition = (
        synth.prepare(document)
        if isinstance(document, SynthInstrumentScore)
        else sample_instrument.prepare(document, {"asset": np.ones((96000, 2))})
    )

    def render(events: list[object]) -> np.ndarray:
        if isinstance(document, SynthInstrumentScore):
            assert isinstance(definition, synth.PreparedSynth)
            actions = synth_trace.prepare(document.body, events, seed=0).actions
            return synth.OfflineSynth(definition, "numpy").advance(actions, 0, 48000)
        assert isinstance(definition, sample_instrument.PreparedSampler)
        actions = trace.prepare(document.body, events, seed=0).actions
        return sample_instrument.OfflineSampler(definition, "numpy").advance(
            actions, 0, 48000
        )

    actual = render([first, second, *changes])
    expected = render([first, *changes]) + render([second])
    check_audio(tmp_path / f"trigger-{kind}-{body_kind}.wav", actual, expected)
    assert not np.allclose(actual, render([first, second]))


@pytest.mark.parametrize("playback", ["loop", "ping_pong"])
def test_sampler_envelope_playback_and_release_survive_restore(
    tmp_path: Path, playback: str
) -> None:
    raw = lfo_score("sampler", "voice").model_dump(mode="json")
    slot = raw["body"]["slots"][0]
    slot["envelope"]["release"][0]["duration"] = "1/40 s"
    slot["envelfos"]["envelfo"] = {
        "kind": "envelope",
        "playback": playback,
        "segments": [{"duration": "1/20 s", "to": 1}],
        "release": [{"duration": "1/40 s", "to": 0}],
    }
    slot["modulation"]["sources"][0]["minimum"] = 0
    slot["modulation"]["routes"][0]["points"][0]["input"] = 0
    document = instrument.SampleInstrumentScore.model_validate(raw)
    events = [
        onset(0, pitch=0.1).model_copy(update={"controls": {}}),
        EnvelfoChange(
            tick=2600,
            ordinal=0,
            name="envelfo",
            part="main",
            trigger_id="note",
            action="shift",
            offset=1.5,
        ),
        Release(tick=3600, ordinal=0, part="main", trigger_id="note"),
    ]
    actions = trace.prepare(document.body, events, seed=0).actions
    definition = sample_instrument.prepare(document, {"asset": np.ones((96000, 2))})
    expected = sample_instrument.OfflineSampler(definition).advance(actions, 0, 48000)
    renderer = sample_instrument.OfflineSampler(definition)
    actual = np.empty_like(expected)
    split = 2493
    for start, end in pairwise((0, 997, 1994, split, 2991, 3988, 4985, 48000)):
        actual[start:end] = renderer.advance(
            [a for a in actions if start <= a.tick < end], start, end
        )
        if end == split:
            snapshot = renderer.snapshot()
    check_audio(tmp_path / f"sampler-envelope-{playback}.wav", actual, expected)
    restored = sample_instrument.OfflineSampler(definition)
    restored.restore(snapshot)
    replay = restored.advance(
        [a for a in actions if split <= a.tick < 48000], split, 48000
    )
    np.testing.assert_allclose(replay, actual[split:], atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_trigger_envelfo_change_reaches_every_started_voice(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    single = lfo_score("synth", "voice")
    assert isinstance(single, SynthInstrumentScore)
    raw = single.model_dump(mode="json")
    layer = raw["body"]["voices"][0].copy()
    layer["name"] = "second-layer"
    raw["body"]["voices"].append(layer)
    layered = SynthInstrumentScore.model_validate(raw)
    events = [
        onset(0, pitch=0.1).model_copy(update={"controls": {}}),
        EnvelfoChange(
            tick=12000,
            ordinal=0,
            name="envelfo",
            part="main",
            trigger_id="note",
            action="pause",
        ),
    ]
    expected_actions = synth_trace.prepare(single.body, events, seed=0).actions
    actual_actions = synth_trace.prepare(layered.body, events, seed=0).actions
    expected = 2 * synth.OfflineSynth(synth.prepare(single), backend).advance(
        expected_actions, 0, 48000
    )
    actual = synth.OfflineSynth(synth.prepare(layered), backend).advance(
        actual_actions, 0, 48000
    )
    check_audio(tmp_path / f"trigger-layers-{backend}.wav", actual, expected)


@pytest.mark.parametrize("kind", ["synth", "sampler"])
@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_library_materializes_envelfo_before_instrument_preparation(
    tmp_path: Path, kind: str, backend: Literal["numpy", "native"]
) -> None:
    inline = lfo_score(kind)
    owner = "voices" if kind == "synth" else "slots"
    raw = inline.model_dump(mode="json")
    raw["body"][owner][0]["envelfos"]["envelfo"] = {
        "kind": "reference",
        "scope": "voice",
        "score": {"selector": "envelfos:vibrato"},
        "parameters": {"speed": 6},
    }
    authored = type(inline).model_validate(raw)
    if isinstance(authored, SynthInstrumentScore):
        with pytest.raises(synth.EngineError, match="materialized before rendering"):
            synth.prepare(authored)
    library = Library(
        [
            Entry(
                library="envelfos",
                address="/vibrato.toml",
                name="vibrato",
                sha256="c" * 64,
                score=EnvelfoScore(
                    name="vibrato",
                    title="Vibrato",
                    parameters={
                        "speed": EnvelfoParameter(
                            unit="hz", default=5, minimum=0.1, maximum=20
                        )
                    },
                    body=LFO(
                        rate=ParameterReference(parameter="speed"),
                        phase=Fraction(1, 4),
                        delay=Fraction(1, 8),
                        fade_in=Fraction(1, 8),
                    ),
                ),
            ),
            Entry(
                library="envelfos", address="/patch.toml", name="patch", score=authored
            ),
        ]
    )
    source: Library | Path = library
    expected_digest = "c" * 64
    if backend == "native":
        root = tmp_path / "scores"
        root.mkdir()
        for entry in library.entries.values():
            assert entry.score is not None
            (root / entry.address.lstrip("/")).write_text(
                score_toml(entry.score), encoding="utf-8"
            )
        source = tmp_path / "library.toml"
        source.write_text(
            '[[libraries]]\nname = "envelfos"\nroot = "scores"\n', encoding="utf-8"
        )
        expected_digest = sha256((root / "vibrato.toml").read_bytes()).hexdigest()
    materialized = materialize_instrument(source, "envelfos:/patch.toml")
    raw_inline = inline.model_dump(mode="json")
    raw_inline["body"][owner][0]["envelfos"]["envelfo"]["rate"] = "6"
    expected = type(inline).model_validate(raw_inline)
    events = [onset(0, pitch=0.1).model_copy(update={"controls": {}})]

    def render(
        document: SynthInstrumentScore | instrument.SampleInstrumentScore,
    ) -> tuple[np.ndarray, EnvelfoOrigin | None]:
        if isinstance(document, SynthInstrumentScore):
            actions = synth.prepare_trace(document, events, seed=0).actions
            renderer = synth.OfflineSynth(synth.prepare(document), backend)
            audio = renderer.advance(actions, 0, 48000)
            voice = renderer.snapshot().definition.instrument.voices[0]
            return audio, voice.envelfos["envelfo"].origin
        actions = sample_instrument.prepare_trace(document.body, events, seed=0).actions
        assets = {"asset": np.full((96000, 2), 0.2)}
        sampler = sample_instrument.OfflineSampler(
            sample_instrument.prepare(document, assets), backend
        )
        audio = sampler.advance(actions, 0, 48000)
        slot = sampler.snapshot().definition.body.slots[0]
        return audio, slot.envelfos["envelfo"].origin

    actual_audio, origin = render(materialized)
    expected_audio, _ = render(expected)
    check_audio(tmp_path / "library-vibrato.wav", actual_audio, expected_audio)
    assert origin is not None
    assert origin.identity == "envelfos:/vibrato.toml"
    assert origin.sha256 == expected_digest


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_named_envelope_modulates_synth_and_releases(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    raw = score().model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelope"]["release"] = [{"duration": "1/4 s", "to": 1}]
    voice.update(
        {
            "envelfos": {
                "envelfo": {
                    "kind": "envelope",
                    "initial": 0,
                    "segments": [{"duration": "1/4 s", "to": 1}],
                    "release": [{"duration": "1/4 s", "to": 0}],
                }
            },
            "bindings": [
                {"name": "envelfo", "kind": "envelfo", "reference": "envelfo"}
            ],
            "modulation": {
                "sources": [
                    {"name": "envelfo", "scope": "voice", "minimum": 0, "maximum": 1}
                ],
                "parameters": [
                    {
                        "target": {"name": "processing", "parameter": "amplitude"},
                        "unit": "ratio",
                        "scope": "voice",
                        "minimum": 0,
                        "maximum": 1,
                        "default": 1,
                    }
                ],
                "routes": [
                    {
                        "name": "shape",
                        "source": "envelfo",
                        "target": {"name": "processing", "parameter": "amplitude"},
                        "operation": "multiply",
                        "unit": "ratio",
                        "points": [
                            {"input": 0, "amount": 0},
                            {"input": 1, "amount": 1},
                        ],
                    }
                ],
            },
        }
    )
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body,
        [
            onset(0, pitch=0.1).model_copy(update={"controls": {}}),
            Release(tick=12000, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    renderer = synth.OfflineSynth(prepared, backend)
    actual = np.concatenate(
        [
            renderer.advance([a for a in actions if start <= a.tick < end], start, end)
            for start, end in ((0, 12000), (12000, 24000), (24000, 48000))
        ]
    )
    assert np.max(np.abs(actual[:100])) < np.max(np.abs(actual[11000:12000]))
    assert np.max(np.abs(actual[23000:])) < np.max(np.abs(actual[12000:13000]))
    check_audio(tmp_path / f"named-envelope-{backend}.wav", actual, actual)
    if backend == "native":
        persistent = synth.PersistentSynth(prepared, voices=4)
        persistent_actual = np.empty_like(actual)
        for start, end in ((0, 997), (997, 12000), (12000, 24925), (24925, 48000)):
            persistent_actual[start:end] = persistent.advance(
                [action for action in actions if start <= action.tick < end],
                start,
                end,
            )
            if end == 24925:
                snapshot = persistent.snapshot()
        restored = synth.PersistentSynth(prepared, voices=4)
        restored.restore(snapshot)
        replay = restored.advance(
            [action for action in actions if 24925 <= action.tick < 48000],
            24925,
            48000,
        )
        check_audio(
            tmp_path / "persistent-named-envelope.wav", persistent_actual, actual
        )
        np.testing.assert_allclose(replay, persistent_actual[24925:], atol=0)


@pytest.mark.parametrize("release_timing", ["event", "voice"])
@pytest.mark.parametrize("hold", ["1/2", "48001/96000"])
@pytest.mark.parametrize("release_duration", ["1/4 s", "0 s"])
def test_named_envelope_releases_before_voice_minimum_hold(
    tmp_path: Path,
    release_timing: Literal["event", "voice"],
    hold: str,
    release_duration: str,
) -> None:
    raw = score().model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["minimum_hold_seconds"] = hold
    voice["envelope"]["release"] = [{"duration": "1/4 s", "to": 0}]
    voice["envelfos"] = {
        "envelfo": {
            "kind": "envelope",
            "initial": 1,
            "segments": [{"duration": "1/4 s", "to": 1}],
            "release": [{"duration": release_duration, "to": 0}],
        }
    }
    voice["bindings"] = [
        {
            "name": "envelfo",
            "kind": "envelfo",
            "reference": "envelfo",
            "release_timing": release_timing,
        }
    ]
    voice["modulation"] = {
        "sources": [{"name": "envelfo", "scope": "voice", "minimum": 0, "maximum": 1}],
        "parameters": [
            {
                "target": {"name": "processing", "parameter": "amplitude"},
                "unit": "ratio",
                "scope": "voice",
                "minimum": 0,
                "maximum": 1,
                "default": 1,
            }
        ],
        "routes": [
            {
                "name": "shape",
                "source": "envelfo",
                "target": {"name": "processing", "parameter": "amplitude"},
                "operation": "multiply",
                "unit": "ratio",
                "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
            }
        ],
    }
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body,
        [
            onset(0, pitch=0.1).model_copy(update={"controls": {}}),
            Release(tick=4800, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    retirement = next(
        a for a in actions if isinstance(a, instrument_trace.VoiceRetirement)
    )
    actions.append(retirement.model_copy(update={"tick": 9600}))
    reference = synth.OfflineSynth(prepared, "numpy").advance(actions, 0, 48000)
    offline = synth.OfflineSynth(prepared, "native")
    offline_first = offline.advance(actions, 0, 20000)
    offline_snapshot = offline.snapshot()
    offline_second = offline.advance([], 20000, 48000)
    offline_replay = synth.OfflineSynth(prepared, "native")
    offline_replay.restore(offline_snapshot)
    np.testing.assert_allclose(offline_replay.advance([], 20000, 48000), offline_second)
    check_audio(
        tmp_path / f"named-envelope-minimum-hold-{release_timing}.wav",
        np.concatenate((offline_first, offline_second)),
        reference,
    )
    persistent = synth.PersistentSynth(prepared, voices=4)
    first = persistent.advance(actions, 0, 20000)
    snapshot = persistent.snapshot()
    second = persistent.advance([], 20000, 48000)
    restored = synth.PersistentSynth(prepared, voices=4)
    restored.restore(snapshot)
    np.testing.assert_allclose(restored.advance([], 20000, 48000), second, atol=0)
    check_audio(
        tmp_path / f"persistent-envelope-minimum-hold-{release_timing}.wav",
        np.concatenate((first, second)),
        reference,
    )
    assert (np.max(np.abs(reference[18000:20000])) > 0.01) == (
        release_timing == "voice"
    )
    if release_timing == "voice":
        stopped_actions = [
            *actions,
            retirement.model_copy(update={"tick": 12000, "action": "stop"}),
        ]
        stopped = synth.OfflineSynth(prepared, "native")
        stopped_audio = stopped.advance(stopped_actions, 0, 48000)
        assert all(s.pending_release is None for s in stopped.snapshot().envelopes)
        check_audio(
            tmp_path / "stopped-envelope-minimum-hold.wav",
            synth.PersistentSynth(prepared, voices=4).advance(
                stopped_actions, 0, 48000
            ),
            stopped_audio,
        )
        assert np.all(stopped_audio[12000:] == 0)


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_release_free_envelope_finishes_after_note_off_and_restores(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelope"]["release"] = [{"duration": "1 s", "to": 1}]
    voice["envelfos"]["envelfo"] = {
        "kind": "envelope",
        "initial": 0,
        "segments": [{"duration": "1/2 s", "to": 1}],
    }
    source = voice["modulation"]["sources"][0]
    source["minimum"] = 0
    route = voice["modulation"]["routes"][0]
    route["points"] = [
        {"input": 0, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    document = SynthInstrumentScore.model_validate(raw)
    actions = synth_trace.prepare(
        document.body,
        [
            onset(0, pitch=0.1).model_copy(update={"controls": {}}),
            Release(tick=12000, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    prepared = synth.prepare(document)
    expected = synth.OfflineSynth(prepared, backend).advance(actions, 0, 48000)
    renderer = synth.OfflineSynth(prepared, backend)
    first = renderer.advance([a for a in actions if a.tick < 18000], 0, 18000)
    snapshot = renderer.snapshot()
    second = renderer.advance([], 18000, 48000)
    restored = synth.OfflineSynth(prepared, backend)
    restored.restore(snapshot)
    replay = restored.advance([], 18000, 48000)
    actual = np.concatenate([first, second])
    check_audio(tmp_path / f"one-shot-envelope-{backend}.wav", actual, expected)
    np.testing.assert_allclose(replay, second, atol=0)
    assert np.max(np.abs(actual[23000:24000])) > np.max(np.abs(actual[11000:12000]))
    assert np.max(np.abs(actual[36000:37000])) == pytest.approx(
        np.max(np.abs(actual[24000:25000]))
    )
    if backend == "native":
        reference = synth.OfflineSynth(prepared, "numpy").advance(actions, 0, 48000)
        np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=1e-9)
        persistent = synth.PersistentSynth(prepared, voices=4)
        chunks = []
        for start, end in ((0, 997), (997, 12000), (12000, 18000), (18000, 48000)):
            chunks.append(
                persistent.advance(
                    [a for a in actions if start <= a.tick < end], start, end
                )
            )
            if end == 18000:
                native_snapshot = persistent.snapshot()
        native_actual = np.concatenate(chunks)
        native_restored = synth.PersistentSynth(prepared, voices=4)
        native_restored.restore(native_snapshot)
        native_replay = native_restored.advance([], 18000, 48000)
        check_audio(
            tmp_path / "one-shot-envelope-persistent.wav", native_actual, expected
        )
        np.testing.assert_allclose(native_replay, native_actual[18000:], atol=0)


@pytest.mark.parametrize("interval", [1, 64])
@pytest.mark.parametrize("clock", ["seconds", "beats"])
def test_staged_lfo_fade_remains_exact_across_single_frame_partitions(
    tmp_path: Path, backend: Literal["numpy", "native"], interval: int, clock: str
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    raw["body"]["voices"][0]["envelfos"]["envelfo"] = {
        "kind": "stages",
        "clock": clock,
        "initial_stage": "wave",
        "stages": [
            {
                "name": "wave",
                "envelfo": {
                    "kind": "lfo",
                    "rate": "3",
                    "phase": "1/7",
                    "center": 0.3,
                    "depth": 0.4,
                    "delay": "3/96000",
                    "fade_in": "4801/96000",
                },
            }
        ],
    }
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body, [onset(0, pitch=0.1).model_copy(update={"controls": {}})], seed=0
    ).actions
    tempo_map = (
        TempoMap.model_validate({"points": [{"at_seconds": 0, "beat": 0, "bpm": 60}]})
        if clock == "beats"
        else None
    )
    renderer = synth.OfflineSynth(
        prepared, backend, control_interval=interval, tempo_map=tempo_map
    )
    whole = renderer.advance(actions, 0, 48000)
    frames = np.arange(48000)
    weights = np.clip((frames - 1.5) / 2400.5, 0, 1)
    values = 0.3 + 0.4 * weights * np.sin(2 * np.pi * (1 / 7 + frames * 3 / 48000))
    expected = np.column_stack((0.625 + 0.375 * values, np.zeros(48000)))
    check_audio(
        tmp_path / f"stage-lfo-{backend}-{interval}-{clock}.wav", whole, expected
    )
    partitioned = synth.OfflineSynth(
        prepared, backend, control_interval=interval, tempo_map=tempo_map
    )
    pieces = [partitioned.advance(actions, 0, 1), partitioned.advance([], 1, 2)]
    saved = partitioned.snapshot()
    # Cross the end of the fade at frame 2402 in both continuations.
    replay_end = 3001
    tail = partitioned.advance([], 2, replay_end)
    partitioned.restore(saved)
    np.testing.assert_array_equal(partitioned.advance([], 2, replay_end), tail)
    np.testing.assert_allclose(
        np.vstack((*pieces, tail)), whole[:replay_end], atol=1e-10, rtol=1e-9
    )


def test_mixed_staged_cycle_and_looping_envelope_keep_scalar_boundary_semantics(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    raw["body"]["voices"][0]["bindings"][0]["output"] = "value"
    raw["body"]["voices"][0]["envelfos"]["envelfo"] = {
        "kind": "patch",
        "envelfos": {
            "wave": {
                "kind": "stages",
                "initial_stage": "wave",
                "stages": [{"name": "wave", "envelfo": {"kind": "lfo", "rate": "8"}}],
            },
            "ramp": {
                "kind": "stages",
                "initial_stage": "ramp",
                "stages": [
                    {
                        "name": "ramp",
                        "envelfo": {
                            "kind": "envelope",
                            "playback": "loop",
                            "segments": [{"duration": "1/16 s", "to": 1}],
                        },
                    }
                ],
            },
            "sum": {"kind": "sum", "inputs": ["wave", "ramp"]},
            "level": {"kind": "affine", "input": "sum", "scale": 0.25, "offset": 0.5},
        },
        "outputs": {"value": "level"},
    }
    document = SynthInstrumentScore.model_validate(raw)
    active_end = 12000
    actions = one_note_trace(document, active_end)
    actual = synth.OfflineSynth(synth.prepare(document), backend).advance(
        actions, 0, 48000
    )
    frames = np.arange(active_end)
    level = 0.5 + 0.25 * (np.sin(2 * np.pi * frames / 6000) + (frames % 3000) / 3000)
    expected = np.zeros_like(actual)
    expected[:active_end, 0] = 0.625 + 0.375 * level
    check_audio(tmp_path / f"mixed-stage-loop-{backend}.wav", actual, expected)


@pytest.mark.parametrize("backend", ["numpy", "native"])
@pytest.mark.parametrize("release_frame", [12000, 12001, 24000])
def test_staged_envelfo_renders_and_restores_at_attack_boundary(
    tmp_path: Path, backend: Literal["numpy", "native"], release_frame: int
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelope"]["release"] = [{"duration": "1 s", "to": 1}]
    voice["envelfos"]["envelfo"] = {
        "kind": "stages",
        "initial_stage": "waiting",
        "stages": [
            {
                "name": "waiting",
                "envelfo": {
                    "kind": "envelope",
                    "initial": 0.0,
                    "polarity": "bipolar",
                    "segments": [{"duration": None}],
                },
            },
            {
                "name": "attack",
                "envelfo": {
                    "kind": "envelope",
                    "initial": "current",
                    "segments": [
                        {
                            "duration": "24001/96000 s"
                            if release_frame == 12001
                            else "1/4 s",
                            "to": 0.6,
                        }
                    ],
                },
            },
            {
                "name": "sway",
                "envelfo": {
                    "kind": "lfo",
                    "rate": "4",
                    "center": 0.6,
                    "depth": 0.2,
                },
            },
            {
                "name": "release",
                "envelfo": {
                    "kind": "envelope",
                    "initial": "current",
                    "segments": [{"duration": "1/4 s", "to": 0.0}],
                },
            },
        ],
        "transitions": [
            {
                "from": ["waiting", "attack", "sway", "release"],
                "event": "note_on",
                "action": {"kind": "enter", "stage": "attack"},
            },
            {
                "from": ["attack"],
                "event": "stage.done",
                "action": {"kind": "enter", "stage": "sway"},
            },
            {
                "from": ["attack", "sway"],
                "event": "note_off",
                "action": {"kind": "enter", "stage": "release"},
            },
            {
                "from": ["release"],
                "event": "stage.done",
                "action": {"kind": "finish"},
            },
        ],
    }
    voice["modulation"]["routes"][0]["points"] = [
        {"input": -1, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body,
        [
            onset(0, pitch=0.1).model_copy(update={"controls": {}}),
            Release(tick=release_frame, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    expected = synth.OfflineSynth(prepared, backend).advance(actions, 0, 48000)
    renderer = synth.OfflineSynth(prepared, backend)
    first = renderer.advance([a for a in actions if a.tick < 18000], 0, 18000)
    snapshot = renderer.snapshot()
    second = renderer.advance([a for a in actions if a.tick >= 18000], 18000, 48000)
    restored = synth.OfflineSynth(prepared, backend)
    restored.restore(snapshot)
    replay = restored.advance([a for a in actions if a.tick >= 18000], 18000, 48000)
    check_audio(
        tmp_path / f"staged-{backend}-{release_frame}.wav",
        np.concatenate((first, second)),
        expected,
    )
    np.testing.assert_allclose(replay, second, atol=0)
    source = snapshot.envelopes[0]
    state = snapshot.graphs[f"{source.setting}:{source.voice_id}"].children[
        f"source-{source.binding_name}"
    ]
    assert state.runtime.stage == ("release" if release_frame < 24000 else "sway")
    if release_frame < 24000:
        assert np.max(np.abs(expected[12000:13000])) > np.max(
            np.abs(expected[23000:24000])
        )
    else:
        assert np.ptp(expected[12000:24000, 0]) > 0.19
    if backend == "native":
        persistent = synth.PersistentSynth(prepared, voices=4)
        native_first = persistent.advance(
            [a for a in actions if a.tick < 18000], 0, 18000
        )
        native_snapshot = persistent.snapshot()
        native_second = persistent.advance(
            [a for a in actions if a.tick >= 18000], 18000, 48000
        )
        native_restored = synth.PersistentSynth(prepared, voices=4)
        native_restored.restore(native_snapshot)
        native_replay = native_restored.advance(
            [a for a in actions if a.tick >= 18000], 18000, 48000
        )
        check_audio(
            tmp_path / f"persistent-staged-{release_frame}.wav",
            np.concatenate((native_first, native_second)),
            expected,
        )
        np.testing.assert_allclose(native_replay, native_second, atol=0)


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_staged_sampler_envelfo_releases_and_restores(
    tmp_path: Path, backend: Literal["numpy", "native"]
) -> None:
    raw = lfo_score("sampler").model_dump(mode="json")
    slot = raw["body"]["slots"][0]
    slot["envelope"]["release"] = [{"duration": "1 s", "to": 1}]
    slot["envelfos"]["envelfo"] = {
        "kind": "stages",
        "initial_stage": "waiting",
        "stages": [
            {
                "name": "waiting",
                "envelfo": {
                    "kind": "envelope",
                    "initial": 0.0,
                    "polarity": "bipolar",
                    "segments": [{"duration": None}],
                },
            },
            {
                "name": "attack",
                "envelfo": {
                    "kind": "envelope",
                    "initial": "current",
                    "segments": [{"duration": "1/4 s", "to": 1.0}],
                },
            },
            {
                "name": "release",
                "envelfo": {
                    "kind": "envelope",
                    "initial": "current",
                    "segments": [{"duration": "1/4 s", "to": 0.0}],
                },
            },
        ],
        "transitions": [
            {
                "from": ["waiting"],
                "event": "note_on",
                "action": {"kind": "enter", "stage": "attack"},
            },
            {
                "from": ["attack"],
                "event": "note_off",
                "action": {"kind": "enter", "stage": "release"},
            },
            {
                "from": ["release"],
                "event": "stage.done",
                "action": {"kind": "finish"},
            },
        ],
    }
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, {"asset": np.ones((96000, 2))})
    actions = trace.prepare(
        document.body,
        [
            onset(0, pitch=440).model_copy(update={"controls": {}}),
            Release(tick=24000, ordinal=0, part="main", trigger_id="note"),
        ],
        seed=0,
    ).actions
    expected = sample_instrument.OfflineSampler(prepared, backend).advance(
        actions, 0, 48000
    )
    renderer = sample_instrument.OfflineSampler(prepared, backend)
    first = renderer.advance([a for a in actions if a.tick < 30000], 0, 30000)
    snapshot = renderer.snapshot()
    second = renderer.advance([], 30000, 48000)
    restored = sample_instrument.OfflineSampler(prepared, backend)
    restored.restore(
        sample_instrument.SamplerSnapshot.model_validate_json(
            snapshot.model_dump_json()
        )
    )
    replay = restored.advance([], 30000, 48000)
    check_audio(
        tmp_path / f"staged-sampler-{backend}.wav",
        np.concatenate((first, second)),
        expected,
    )
    np.testing.assert_allclose(replay, second, atol=0)
    source = snapshot.envelopes[0]
    state = snapshot.graphs[f"{source.setting}:{source.voice_id}"].children[
        f"source-{source.binding_name}"
    ]
    assert state.runtime.stage == "release"
    assert expected[24000, 0] > expected[36000, 0]


@pytest.mark.parametrize("backend", ["numpy", "native"])
@pytest.mark.parametrize("cascade", [False, True])
@pytest.mark.parametrize("position", ["1/4", "24001/96000"])
def test_staged_marker_cues_another_envelfo_at_exact_time(
    tmp_path: Path, backend: Literal["numpy", "native"], cascade: bool, position: str
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"] = {
        "clock": {
            "kind": "stages",
            "initial_stage": "lfo",
            "stages": [
                {
                    "name": "lfo",
                    "envelfo": {
                        "kind": "lfo",
                        "rate": "1",
                        "markers": [{"name": "peak", "position": position}],
                    },
                }
            ],
        },
        "level": {
            "kind": "stages",
            "initial_stage": "waiting",
            "stages": [
                {
                    "name": "waiting",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 0.0,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                },
                {
                    "name": "bright",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 1.0,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                },
            ],
            "transitions": [
                {
                    "from": ["waiting"],
                    "event": "cue.brighten",
                    "action": {"kind": "enter", "stage": "bright"},
                }
            ],
        },
    }
    voice["bindings"] = [
        {"name": "clock", "kind": "envelfo", "reference": "clock"},
        {"name": "level", "kind": "envelfo", "reference": "level"},
    ]
    voice["modulation"]["sources"] = [
        {"name": "clock", "scope": "voice", "minimum": -1, "maximum": 1},
        {"name": "level", "scope": "voice", "minimum": -1, "maximum": 1},
    ]
    voice["modulation"]["routes"][0]["source"] = "level"
    voice["event_connections"] = [
        {
            "source": "clock",
            "port": "peak",
            "destination": "level",
            "cue": "brighten",
        }
    ]
    if cascade:
        voice["envelfos"]["relay"] = {
            "kind": "stages",
            "initial_stage": "waiting",
            "stages": [
                {
                    "name": "waiting",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 0.0,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                }
            ],
            "transitions": [
                {"from": ["waiting"], "event": "cue.fire", "action": {"kind": "finish"}}
            ],
        }
        voice["bindings"].append(
            {"name": "relay", "kind": "envelfo", "reference": "relay"}
        )
        voice["modulation"]["sources"].append(
            {"name": "relay", "scope": "voice", "minimum": -1, "maximum": 1}
        )
        voice["event_connections"] = [
            {"source": "clock", "port": "peak", "destination": "relay", "cue": "fire"},
            {
                "source": "relay",
                "port": "done",
                "destination": "level",
                "cue": "brighten",
            },
        ]
    document = SynthInstrumentScore.model_validate(raw)
    clock = document.body.voices[0].envelfos["clock"]
    probe = advance_envelfo(
        clock,
        initial_envelfo(clock, Fraction(0)),
        Fraction(12001, 48000),
    )
    assert [e.port for e in probe.events] == ["peak"]
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body,
        [onset(0, pitch=0.1).model_copy(update={"controls": {}})],
        seed=0,
    ).actions
    expected = synth.OfflineSynth(prepared, backend).advance(actions, 0, 48000)
    renderer = synth.OfflineSynth(prepared, backend)
    first = renderer.advance(actions, 0, 16000)
    snapshot = renderer.snapshot()
    source = snapshot.envelopes[1]
    state = snapshot.graphs[f"{source.setting}:{source.voice_id}"].children[
        f"source-{source.binding_name}"
    ]
    assert state.runtime.stage == "bright"
    second = renderer.advance([], 16000, 48000)
    restored = synth.OfflineSynth(prepared, backend)
    restored.restore(snapshot)
    replay = restored.advance([], 16000, 48000)
    case = f"{cascade}-{position.replace('/', '-')}"
    check_audio(
        tmp_path / f"staged-connection-{backend}-{case}.wav",
        np.concatenate((first, second)),
        expected,
    )
    np.testing.assert_allclose(replay, second, atol=0)
    assert expected[12000, 0] == pytest.approx(1 if position == "1/4" else 0.625)
    assert expected[12001, 0] == pytest.approx(1)
    if backend == "native":
        persistent = synth.PersistentSynth(prepared, voices=4)
        native_first = persistent.advance(actions, 0, 16000)
        native_snapshot = persistent.snapshot()
        native_second = persistent.advance([], 16000, 48000)
        native_restored = synth.PersistentSynth(prepared, voices=4)
        native_restored.restore(native_snapshot)
        native_replay = native_restored.advance([], 16000, 48000)
        check_audio(
            tmp_path / f"persistent-staged-connection-{case}.wav",
            np.concatenate((native_first, native_second)),
            expected,
        )
        np.testing.assert_allclose(native_replay, native_second, atol=0)


@pytest.mark.parametrize("child_kind", ["lfo", "stages", "stage-done"])
@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_patch_named_event_output_cues_stage(
    tmp_path: Path, backend: Literal["numpy", "native"], child_kind: str
) -> None:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    pulse = {
        "kind": "lfo",
        "rate": "1",
        "markers": [{"name": "peak", "position": "1/4"}],
    }
    if child_kind != "lfo":
        pulse = {
            "kind": "stages",
            "initial_stage": "playing",
            "stages": [
                {
                    "name": "playing",
                    "envelfo": pulse
                    if child_kind == "stages"
                    else {
                        "kind": "envelope",
                        "segments": [{"duration": "1/4 s", "to": 1}],
                    },
                }
            ],
        }
    voice["envelfos"] = {
        "patch": {
            "kind": "patch",
            "envelfos": {"carrier": {"kind": "lfo", "rate": "1"}, "pulse": pulse},
            "outputs": {"signal": "carrier"},
            "event_outputs": {
                "strike": "pulse.stage.done"
                if child_kind == "stage-done"
                else "pulse.peak"
            },
        },
        "level": {
            "kind": "stages",
            "initial_stage": "waiting",
            "stages": [
                {
                    "name": "waiting",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 0,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                },
                {
                    "name": "bright",
                    "envelfo": {
                        "kind": "envelope",
                        "initial": 1,
                        "polarity": "bipolar",
                        "segments": [{"duration": None}],
                    },
                },
            ],
            "transitions": [
                {
                    "from": ["waiting"],
                    "event": "cue.brighten",
                    "action": {"kind": "enter", "stage": "bright"},
                }
            ],
        },
    }
    voice["bindings"] = [
        {"name": "patch", "kind": "envelfo", "reference": "patch", "output": "signal"},
        {"name": "level", "kind": "envelfo", "reference": "level"},
    ]
    voice["modulation"]["sources"] = [
        {"name": "patch", "scope": "voice", "minimum": -1, "maximum": 1},
        {"name": "level", "scope": "voice", "minimum": -1, "maximum": 1},
    ]
    voice["modulation"]["routes"][0]["source"] = "level"
    voice["event_connections"] = [
        {"source": "patch", "port": "strike", "destination": "level", "cue": "brighten"}
    ]
    document = SynthInstrumentScore.model_validate(raw)
    prepared = synth.prepare(document)
    actions = synth_trace.prepare(
        document.body,
        [onset(0, pitch=0.1).model_copy(update={"controls": {}})],
        seed=0,
    ).actions
    expected = synth.OfflineSynth(prepared, backend).advance(actions, 0, 48000)
    renderer = synth.OfflineSynth(prepared, backend)
    first = renderer.advance(actions, 0, 16000)
    snapshot = renderer.snapshot()
    second = renderer.advance([], 16000, 48000)
    restored = synth.OfflineSynth(prepared, backend)
    restored.restore(snapshot)
    np.testing.assert_allclose(restored.advance([], 16000, 48000), second, atol=0)
    check_audio(
        tmp_path / f"patch-event-{child_kind}-{backend}.wav",
        np.concatenate((first, second)),
        expected,
    )
    assert expected[12000, 0] == pytest.approx(1)
    if backend == "native":
        persistent = synth.PersistentSynth(prepared, voices=4)
        native_first = persistent.advance(actions, 0, 16000)
        native_snapshot = persistent.snapshot()
        native_second = persistent.advance([], 16000, 48000)
        native_restored = synth.PersistentSynth(prepared, voices=4)
        native_restored.restore(native_snapshot)
        np.testing.assert_allclose(
            native_restored.advance([], 16000, 48000), native_second, atol=0
        )
        check_audio(
            tmp_path / f"patch-event-{child_kind}-persistent.wav",
            np.concatenate((native_first, native_second)),
            expected,
        )


@pytest.mark.parametrize("kind", ["synth", "sampler"])
@pytest.mark.parametrize("scope", ["voice", "part", "instrument"])
def test_lfo_scopes_silent_time_release_tails_and_restores(
    tmp_path: Path, backend: Literal["numpy", "native"], kind: str, scope: str
) -> None:
    document = lfo_score(kind, scope)
    events = [
        onset(6000, pitch=0.1).model_copy(update={"controls": {}}),
        onset(12000, "second", pitch=0.1).model_copy(update={"controls": {}}),
        onset(12000, "third", part="other", pitch=0.1).model_copy(
            update={"controls": {}, "ordinal": 1}
        ),
        Release(tick=18000, ordinal=0, part="main", trigger_id="note"),
        onset(24000, pitch=0.1).model_copy(update={"controls": {}}),
    ]
    if isinstance(document, SynthInstrumentScore):
        prepared = synth.prepare(document)
        actions = synth_trace.prepare(document.body, events, seed=0).actions
        renderer = synth.OfflineSynth(prepared, backend)
    else:
        prepared = sample_instrument.prepare(document, {"asset": np.ones((96000, 2))})
        actions = trace.prepare(document.body, events, seed=0).actions
        renderer = sample_instrument.OfflineSampler(prepared, backend)
    chunks: list[np.ndarray] = []
    for start, end in pairwise(
        sorted(
            {0, 6000, 12000, 18000, 24000, 24001, 30000, 48000, *range(0, 48000, 997)}
        )
    ):
        chunks.append(
            renderer.advance([a for a in actions if start <= a.tick < end], start, end)
        )
        if end in (12000, 24001):
            saved = renderer.snapshot().model_dump_json()
            if isinstance(prepared, synth.PreparedSynth):
                restored = synth.OfflineSynth(prepared, backend)
                restored.restore(synth.SynthSnapshot.model_validate_json(saved))
            else:
                restored = sample_instrument.OfflineSampler(prepared, backend)
                restored.restore(
                    sample_instrument.SamplerSnapshot.model_validate_json(saved)
                )
            renderer.advance([], end, end + 1)
            assert restored.snapshot().model_dump_json() == saved
            renderer = restored
    frames = np.arange(48000)
    expected_gain = np.zeros(48000)
    for start in (6000, 12000, 12000, 24000):
        age = frames - (start if scope == "voice" else 0)
        value = np.sin(2 * np.pi * (0.25 + age / 12000))
        weight = np.clip((age - 6000) / 6000, 0, 1)
        amplitude = 1 + weight * (0.625 + 0.375 * value - 1)
        envelope = np.clip(1 - (frames - 18000) / 12000, 0, 1) if start == 6000 else 1
        expected_gain += (frames >= start) * amplitude * envelope
    expected = np.column_stack(
        [expected_gain, np.zeros(48000) if kind == "synth" else 1.25 * expected_gain]
    )
    check_audio(tmp_path / "scoped-lfo.wav", np.concatenate(chunks), expected)
    assert (
        len(renderer.snapshot().lfos) == {"voice": 4, "part": 2, "instrument": 1}[scope]
    )


@pytest.mark.parametrize("kind", ["synth", "sampler"])
def test_named_lfo_names_remain_local_to_settings_and_instances(
    tmp_path: Path, backend: Literal["numpy", "native"], kind: str
) -> None:
    scope = "instrument" if kind == "synth" else "voice"
    raw = lfo_score(kind, scope).model_dump(mode="json")
    entries = raw["body"]["voices" if kind == "synth" else "slots"]
    entries.append(
        {
            **entries[0],
            "name": "second",
            "envelfos": {
                "envelfo": {"kind": "lfo", "rate": "0", "phase": "3/4", "scope": scope}
            },
        }
    )
    event = onset(pitch=0.1).model_copy(update={"controls": {}})
    if kind == "synth":
        document = SynthInstrumentScore.model_validate(raw)
        prepared = synth.prepare(document)
        actions = synth_trace.prepare(document.body, [event], seed=0).actions
        first = synth.OfflineSynth(prepared, backend)
        second = synth.OfflineSynth(prepared, backend)
    else:
        document = instrument.SampleInstrumentScore.model_validate(raw)
        prepared = sample_instrument.prepare(document, {"asset": np.ones((96000, 2))})
        actions = trace.prepare(document.body, [event], seed=0).actions
        first = sample_instrument.OfflineSampler(prepared, backend)
        second = sample_instrument.OfflineSampler(prepared, backend)
    actual = first.advance(actions, 0, 48000)
    frames = np.arange(48000)
    first_gain = 1 + np.clip((frames - 6000) / 6000, 0, 1) * (
        -0.375 + 0.375 * np.cos(2 * np.pi * frames / 12000)
    )
    gains = first_gain + 0.25
    expected = np.column_stack(
        [gains, np.zeros(48000) if kind == "synth" else gains * 1.25]
    )
    check_audio(tmp_path / "local-lfo-names.wav", actual, expected)
    assert second.snapshot().lfos == []
    np.testing.assert_allclose(
        second.advance(actions, 0, 48000), expected, atol=1e-10, rtol=1e-9
    )

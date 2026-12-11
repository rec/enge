from itertools import pairwise
from math import cos, pi, sin
from pathlib import Path

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor import instrument_trace
from ufor.events import ControlChange
from ufor.samples import instrument, trace

from enge import live, sample_instrument
from enge.synth import EngineError


def test_native_samplers_reject_nonportable_crossfade_smoothing() -> None:
    raw = sample_score().model_dump(mode="json")
    raw["body"]["settings"]["controls"] = {"expression": {}}
    raw["body"]["slots"][0]["crossfades"] = [
        {
            "input": "control",
            "control": "expression",
            "start": 0,
            "end": 1,
            "direction": "in",
            "smoothing_seconds": 1e-20,
        }
    ]
    document = instrument.SampleInstrumentScore.model_validate(raw)
    definition = sample_instrument.prepare(
        document, {"asset": np.tile([0.1, 0.2], (96000, 1))}
    )
    sample_instrument.OfflineSampler(definition, "numpy")
    with pytest.raises(EngineError, match="64-bit"):
        sample_instrument.OfflineSampler(definition, "native")
    with pytest.raises(EngineError, match="64-bit"):
        sample_instrument.PersistentSampler(definition)


@pytest.mark.parametrize("curve", ["linear", "equal_power"])
@pytest.mark.parametrize("position", [0.0, 0.5, 1.0])
def test_latched_layer_weights_preserve_silent_voices_and_sum_without_normalizing(
    tmp_path: Path, curve: str, position: float
) -> None:
    raw = sample_score().model_dump(mode="json")
    slot = raw["body"]["slots"][0]
    raw["body"]["slots"] = [
        slot
        | {
            "name": f"layer-{i}",
            "crossfades": [
                {
                    "input": "key",
                    "start": 0,
                    "end": 100,
                    "direction": direction,
                    "curve": curve,
                },
                {
                    "input": "velocity",
                    "start": 0,
                    "end": 1,
                    "direction": direction,
                    "curve": curve,
                },
            ],
        }
        for i, direction in enumerate(["in", "out", "in"])
    ]
    document = instrument.SampleInstrumentScore.model_validate(raw)
    definition = sample_instrument.prepare(
        document, {"asset": np.tile([0.1, 0.2], (96000, 1))}
    )
    split, second_note, active_end = 1703, 2400, 4200
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=440).model_copy(
                update={
                    "controls": {},
                    "key": round(position * 100),
                    "velocity": position,
                }
            ),
            onset(second_note, "second", pitch=440).model_copy(
                update={
                    "controls": {},
                    "key": round((1 - position) * 100),
                    "velocity": 1 - position,
                }
            ),
        ],
        seed=0,
    ).actions
    started = [
        a.voice_id for a in actions if isinstance(a, instrument_trace.VoiceStart)
    ]
    actions.extend(
        instrument_trace.VoiceRetirement(
            tick=active_end,
            ordinal=i,
            voice_id=voice_id,
            action="stop",
            cause="transport_stop",
        )
        for i, voice_id in enumerate(started)
    )
    if curve == "linear" or position in (0.0, 1.0):
        incoming, outgoing = position, 1 - position
    else:
        incoming, outgoing = sin(pi * position / 2), cos(pi * position / 2)
    gain = 2 * incoming**2 + outgoing**2
    expected = np.zeros((48000, 2))
    expected[:active_end] = [0.1 * gain, 0.225 * gain]
    later_gain = 2 * outgoing**2 + incoming**2
    expected[second_note:active_end] += [0.1 * later_gain, 0.225 * later_gain]
    early = [a for a in actions if a.tick < split]
    later = [a for a in actions if a.tick >= split]
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(definition, backend)
        first = renderer.advance(early, 0, split)
        saved = renderer.snapshot()
        assert len(saved.voices) == 3
        restored = sample_instrument.OfflineSampler(definition, backend)
        restored.restore(saved)
        tail = renderer.advance(later, split, 48000)
        check_audio(
            tmp_path / f"layers-{backend}.wav", np.concatenate([first, tail]), expected
        )
        np.testing.assert_array_equal(restored.advance(later, split, 48000), tail)
    source = sample_instrument.PersistentSampler(definition)
    engine = live.NativeLiveEngine({"sample": source}, 48000)
    actual = np.empty((48000, 2))
    engine.advance_into({"sample": early}, [], 0, split, actual[:split])
    saved_live = engine.snapshot()
    engine.advance_into({"sample": later}, [], split, 48000, actual[split:])
    check_audio(tmp_path / "layers-live.wav", actual, expected)
    engine.restore(saved_live)
    replay = np.empty((48000 - split, 2))
    engine.advance_into({"sample": later}, [], split, 48000, replay)
    np.testing.assert_array_equal(replay, actual[split:])


@pytest.mark.parametrize("curve", ["linear", "equal_power"])
@pytest.mark.parametrize("scope", ["instrument", "part", "trigger"])
@pytest.mark.parametrize("delay", [0, 150])
def test_live_layer_weights_smooth_before_mapping_and_restore(
    tmp_path: Path, curve: str, scope: str, delay: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = sample_score().model_dump(mode="json")
    raw["body"]["settings"]["controls"] = {"expression": {"default": 0.25}}
    raw["body"]["slots"][0]["playback"]["start_delay_seconds"] = delay / 48000
    note_at, split, active_end = 500, 1377, 5400
    changes = [(250, 1), (1000, 0), (3500, 1)]
    slot = raw["body"]["slots"][0]
    raw["body"]["slots"] = [
        slot
        | {
            "name": f"layer-{i}",
            "crossfades": [
                {
                    "input": "control",
                    "control": "expression",
                    "scope": scope,
                    "start": 0.25,
                    "end": 0.75,
                    "direction": d,
                    "curve": curve,
                    "smoothing_seconds": 0.0312578125,
                },
                {
                    "input": "control",
                    "control": "expression",
                    "scope": scope,
                    "start": 0,
                    "end": 1,
                    "direction": "out" if d == "in" else "in",
                    "curve": curve,
                    "smoothing_seconds": 0.015625,
                },
            ],
        }
        for i, d in enumerate(["in", "out", "in"])
    ]
    document = instrument.SampleInstrumentScore.model_validate(raw)
    definition = sample_instrument.prepare(
        document, {"asset": np.tile([0.1, 0.2], (96000, 1))}
    )
    events = [
        onset(note_at, pitch=440).model_copy(update={"controls": {"expression": 0.25}}),
        *[
            ControlChange(
                tick=t,
                ordinal=0,
                control="expression",
                value=v,
                scope=scope,
                part=None if scope == "instrument" else "main",
                trigger_id="note" if scope == "trigger" else None,
            )
            for t, v in changes
        ],
    ]
    actions = trace.prepare(document.body, events, seed=0).actions
    voice_ids = [
        a.voice_id for a in actions if isinstance(a, instrument_trace.VoiceStart)
    ]
    actions.extend(
        instrument_trace.VoiceRetirement(
            tick=active_end,
            ordinal=i,
            voice_id=voice_id,
            action="stop",
            cause="transport_stop",
        )
        for i, voice_id in enumerate(voice_ids)
    )
    before = [a for a in actions if a.tick < split]
    after = [a for a in actions if a.tick >= split]
    boundaries = (*range(split, active_end, 997), active_end, 48000)
    weights = []
    for duration, low, high in [(1500.375, 0.25, 0.75), (750, 0, 1)]:
        values = np.full(48000, 0.25)
        for at, target in changes:
            if at < note_at and scope == "trigger":
                continue
            previous = values[at]
            values[at:] = previous + (target - previous) * np.minimum(
                1, np.arange(48000 - at) / duration
            )
        position = np.clip((values - low) / (high - low), 0, 1)
        incoming, outgoing = position, 1 - position
        if curve == "equal_power":
            incoming = np.where(position == 1, 1, np.sin(pi * position / 2))
            outgoing = np.where(position == 1, 0, np.cos(pi * position / 2))
        weights.append((incoming, outgoing))
    gain = 2 * weights[0][0] * weights[1][1] + weights[0][1] * weights[1][0]
    gain[: note_at + delay] = 0
    gain[active_end:] = 0
    expected = gain[:, None] * [0.1, 0.225]

    def unexpected_python_weight(*args: object) -> np.ndarray:
        pytest.fail("Native sampler used the Python crossfade calculation")

    for backend in ("numpy", "native", "persistent"):
        if backend == "native":
            monkeypatch.setattr(
                sample_instrument, "_crossfade_weight", unexpected_python_weight
            )
        renderer = (
            sample_instrument.PersistentSampler(definition)
            if backend == "persistent"
            else sample_instrument.OfflineSampler(definition, backend)
        )
        first = renderer.advance(before, 0, split)
        saved = type(renderer.snapshot()).model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        tail = renderer.advance(after, split, 48000)
        check_audio(
            tmp_path / f"control-layers-{backend}.wav",
            np.concatenate([first, tail]),
            expected,
        )
        renderer.restore(saved)
        pieces = []
        for start, end in pairwise(boundaries):
            pieces.append(
                renderer.advance(
                    [a for a in after if start <= a.tick < end], start, end
                )
            )
        np.testing.assert_allclose(np.concatenate(pieces), tail, atol=1e-14, rtol=0)
    source = sample_instrument.PersistentSampler(definition)
    engine = live.NativeLiveEngine({"sample": source}, 48000)
    actual = np.empty((48000, 2))
    engine.advance_into({"sample": before}, [], 0, split, actual[:split])
    snapshot = engine.snapshot()
    engine.advance_into(
        {"sample": after},
        [],
        split,
        48000,
        actual[split:],
    )
    check_audio(tmp_path / "control-layers-native-live.wav", actual, expected)
    engine.restore(snapshot)
    replay = np.empty((48000 - split, 2))
    for start, end in pairwise(boundaries):
        engine.advance_into(
            {"sample": [a for a in after if start <= a.tick < end]},
            [],
            start,
            end,
            replay[start - split : end - split],
        )
    np.testing.assert_array_equal(replay, actual[split:])

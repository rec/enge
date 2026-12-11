from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import change, dynamic_score, onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.envelfo import Envelope
from ufor.events import KeyPressure, Release, Trigger
from ufor.samples import instrument, trace
from ufor.samples.playback import Slice
from ufor.segments import Segment

from enge import _native, live, sample_instrument
from enge.synth import EngineError


@pytest.mark.parametrize("backend", ["numpy", "native", "live"])
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "separate"])
def test_key_pressure_shares_one_callback_through_voice_slot_reuse(
    backend: Literal["numpy", "native", "live"], shared: bool, tmp_path: Path
) -> None:
    rate = 48000
    block = 256
    left_end = 784
    replay_onset = 1344
    replay_end = replay_onset + left_end - block
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["inputs"][0]["stream"]["kinds"].append("key_pressure")
    body = raw["body"]
    body["settings"].update(controls={"pressure": {}}, key_pressure_control="pressure")
    body["slices"].append(
        {"name": "short", "asset": "asset", "end_frame": left_end - block}
    )
    target = {"name": "processing", "parameter": "amplitude"}
    body["slots"] = [
        {
            "name": side,
            "slice": selection,
            "mapping": {
                "lowest_key": key,
                "highest_key": key,
                "pitch_tracking": False,
            },
            "channels": [{"input": "a", "output": side, "gain": 1}],
            "bindings": [
                {
                    "name": "lane",
                    "kind": "control",
                    "control": "pressure",
                    "smoothing": "0.002 s",
                    "callback": {
                        "points": [0.875, 0],
                        "step": 0.25,
                        "key_pressure_group": group,
                    },
                }
            ],
            "modulation": {
                "sources": [
                    {"name": "lane", "scope": "trigger", "minimum": 0, "maximum": 1}
                ],
                "parameters": [
                    {
                        "target": target,
                        "unit": "ratio",
                        "scope": "voice",
                        "minimum": 0,
                        "maximum": 1,
                        "default": 1,
                    }
                ],
                "routes": [
                    {
                        "name": "gain",
                        "source": "lane",
                        "target": target,
                        "unit": "ratio",
                        "operation": "multiply",
                        "points": [
                            {"input": 0, "amount": 0},
                            {"input": 1, "amount": 1},
                        ],
                    }
                ],
            },
        }
        for side, selection, key, group in [
            ("left", "short", 60, "first"),
            ("right", "slice", 61, "first" if shared else "second"),
        ]
    ]
    document = instrument.SampleInstrumentScore.model_validate(raw)
    sample = np.tile([0.25, 0.0], (rate, 1))
    prepared = sample_instrument.prepare(document, {"asset": sample})
    events = [
        Trigger(tick=256, ordinal=0, part="main", trigger_id="left", key=60),
        Trigger(tick=320, ordinal=0, part="main", trigger_id="right", key=61),
        Trigger(tick=replay_onset, ordinal=0, part="main", trigger_id="reused", key=60),
        *(
            KeyPressure(tick=t, ordinal=0, part="main", key=k, value=v)
            for t, k, v in [
                (32, 61, 0.25),
                (352, 60, 1),
                (480, 60, 0.5),
                (600, 61, 0.5),
                (620, 60, 0.875),
                (900, 60, 0),
                (950, 61, 0.75),
            ]
        ),
    ]
    actions = sample_instrument.prepare_trace(prepared, events, seed=0).actions
    actual = np.empty((rate, 2))
    if backend == "live":
        engine = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared)}, rate
        )
    else:
        renderer = sample_instrument.OfflineSampler(prepared, backend)
    for start, end in [(n, n + block) for n in range(0, 2304, block)] + [(2304, rate)]:
        batch = [a for a in actions if start <= a.tick < end]
        if backend == "live":
            saved = engine.snapshot() if start in (768, 1280) else None
            engine.advance_into({"sample": batch}, [], start, end, actual[start:end])
            if saved is not None:
                engine.restore(saved)
                replay = np.empty_like(actual[start:end])
                engine.advance_into({"sample": batch}, [], start, end, replay)
                np.testing.assert_array_equal(replay, actual[start:end])
        elif start in (768, 1280):
            split = start + 32
            actual[start:split] = renderer.advance(
                batch, start, split, callback_end=end
            )
            snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
                renderer.snapshot().model_dump_json()
            )
            actual[split:end] = renderer.advance([], split, end)
            renderer = sample_instrument.OfflineSampler(prepared, backend)
            renderer.restore(snapshot)
            np.testing.assert_array_equal(
                renderer.advance([], split, end), actual[split:end]
            )
            if not shared and start == 1280:
                # Older snapshots held only the groups requested before the split.
                callback = snapshot.envelope_callback
                assert callback is not None
                old = snapshot.model_copy(
                    update={
                        "callback_voice_slots": {},
                        "envelope_callback": callback.model_copy(
                            update={
                                "key_pressure_values": {
                                    "main": {
                                        i: v
                                        for i, v in callback.key_pressure_values[
                                            "main"
                                        ].items()
                                        if v == 0
                                    }
                                }
                            }
                        ),
                    }
                )
                renderer.restore(
                    sample_instrument.SamplerSnapshot.model_validate_json(
                        old.model_dump_json()
                    )
                )
                np.testing.assert_array_equal(
                    renderer.advance([], split, end), actual[split:end]
                )
        else:
            actual[start:end] = renderer.advance(batch, start, end, callback_end=end)

    expected = np.zeros_like(actual)
    previous = np.array([0.75, 0.75])
    ramp = np.minimum(np.arange(1, block + 1) / 96, 1)[:, None]
    for start, values in [
        (256, (0.25, 0.25 if shared else 0.5)),
        (512, (0, 0 if shared else 0.25)),
        (768, (0.75, 0.75 if shared else 0)),
        (1024, (0 if shared else 0.75, 0)),
        (1280, (0.75, 0.75 if shared else 0)),
        (1536, (0.75, 0.75 if shared else 0)),
        (1792, (0.75, 0.75 if shared else 0)),
        (2048, (0.75, 0)),
    ]:
        next_level = np.array(values)
        expected[start : start + block] = 0.25 * (
            previous + ramp * (next_level - previous)
        )
        previous = next_level
    expected[:320, 1] = 0
    expected[left_end:replay_onset, 0] = 0
    expected[replay_end:, 0] = 0
    check_audio(tmp_path / "callback-key-pressure.wav", actual, expected, atol=1e-6)


@pytest.mark.parametrize("scope", ["instrument", "part", "trigger"])
@pytest.mark.parametrize("interpolation", ["linear", "step", "exponential"])
def test_authored_sample_controls_preserve_contexts_and_inherited_routes(
    tmp_path: Path, scope: str, interpolation: str
) -> None:
    raw = sample_score(native_rate=24000).model_dump(mode="json")
    dynamic = dynamic_score(scope, smoothing="1201/96000").model_dump(mode="json")[
        "body"
    ]
    common = raw["body"]["settings"]
    common["controls"] = dynamic["controls"]
    common["envelope"] = {
        "segments": [{"duration": 0, "to": 1}],
        "release": [{"duration": "1/8 s", "to": 0}],
    }
    settings = dynamic["voices"][0]
    settings["modulation"]["routes"][0].update(
        interpolation=interpolation,
        points=[{"input": x, "amount": y} for x, y in [(0, 0.1), (0.5, 0.75), (1, 1)]],
    )
    common.update({n: settings[n] for n in ("modulation", "bindings")})
    raw["body"]["groups"] = [
        {"name": "group", **{n: settings[n] for n in ("modulation", "bindings")}}
    ]
    raw["body"]["groups"][0]["bindings"] = dynamic_score(scope).model_dump(mode="json")[
        "body"
    ]["voices"][0]["bindings"]
    slot = raw["body"]["slots"][0]
    for name in ("bindings", "modulation"):
        slot.pop(name, None)
    slot["group"] = "group"
    slot["playback"]["start_delay_seconds"] = 0.0025
    document = instrument.SampleInstrumentScore.model_validate(raw)
    ramp = np.arange(96000) / 96000
    definition = sample_instrument.prepare(
        document, {"asset": np.column_stack([ramp, 1 - ramp])}
    )
    actions = trace.prepare(
        document.body,
        [
            change(0, 1, scope=scope),
            onset(250, pitch=440),
            onset(750, "other", "other", pitch=330),
            change(375, 0.1, scope=scope),
            change(426, 0.8, scope=scope),
            change(1000, 0.5, control="bend", scope=scope),
            Release(tick=1500, ordinal=0, part="main", trigger_id="note"),
            onset(3000, pitch=220, gain=0.2),
            change(3250, 0.4, scope=scope),
            Release(tick=4500, ordinal=0, part="main", trigger_id="note"),
            Release(tick=4750, ordinal=0, part="other", trigger_id="other"),
        ],
        seed=0,
    ).actions
    expected = sample_instrument.OfflineSampler(definition).advance(actions, 0, 48000)
    source = sample_instrument.PersistentSampler(definition, voices=3)
    engine = live.NativeLiveEngine({"sample": source}, 48000)
    actual = np.empty((48000, 2))
    before_onset, split = 125, 3503
    engine.advance_into(
        {"sample": [a for a in actions if a.tick < before_onset]},
        [],
        0,
        before_onset,
        actual[:before_onset],
    )
    engine.advance_into(
        {"sample": [a for a in actions if before_onset <= a.tick < split]},
        [],
        before_onset,
        split,
        actual[before_onset:split],
    )
    saved = engine.snapshot()
    engine.advance_into(
        {"sample": [a for a in actions if a.tick >= split]},
        [],
        split,
        48000,
        actual[split:],
    )
    check_audio(tmp_path / "authored-native-controls.wav", actual, expected)
    engine.restore(saved)
    replay = np.empty((48000 - split, 2))
    for start in range(split, 48000, 997):
        end = min(start + 997, 48000)
        engine.advance_into(
            {"sample": [a for a in actions if start <= a.tick < end]},
            [],
            start,
            end,
            replay[start - split : end - split],
        )
    np.testing.assert_array_equal(replay, actual[split:])
    if scope != "instrument":
        limited = live.NativeLiveEngine(
            {
                "sample": sample_instrument.PersistentSampler(
                    definition, context_capacity=1
                )
            },
            48000,
        )
        with pytest.raises(EngineError, match="context capacity"):
            limited.advance_into(
                {"sample": actions}, [], 0, 48000, np.empty_like(actual)
            )


@pytest.mark.parametrize("scope", [0, 1, 2])
@pytest.mark.parametrize("interpolation", [0, 1, 2])
def test_sample_controls_follow_scopes_delays_and_snapshot_continuation(
    tmp_path: Path, scope: int, interpolation: int
) -> None:
    audio = (np.arange(192000, dtype=np.float64) / 192000)[:, None]
    runtime = _native.LiveRuntime.empty(48000, 1, 48000, 64)
    source = runtime.add_sample(
        _native.SampleTraversal(
            _native.SampleBuffer(audio),
            Slice(name="slice", asset="audio", end_frame=len(audio)).model_dump_json(),
            "{}",
            48000,
        ),
        np.ones((1, 1)),
        Envelope(
            initial=1,
            segments=[Segment(duration=0, to=1)],
            release=[Segment(duration=0, to=0)],
        ).model_dump_json(),
        0,
        1,
        4,
        ([], np.empty((0, 1, 2)), np.empty((1, 0, 2))),
        False,
    )
    runtime.set_sample_controls(
        source,
        np.array([[0.25, scope, 0, 1, 0, 1], [0.25, scope, 3, 0, 0, 1]]),
        [(4801, 2), (4801, 2)],
        [1, 0, 2, 0, -120000, 120000, 0.5, 0, 2, 0, -120000, 120000],
        [(interpolation, [(0, 0.1), (0.5, 0.75), (1, 1)]), (0, [(0, 0), (1, 1200)])],
        1,
        [],
        [],
    )
    context = -1 if scope == 0 else 0
    actions = [] if scope == 0 else [[0, 9, 0, scope, 0, 0]]
    if scope:
        actions.extend([[0, 10, 0, 0, 0.1, 0], [0, 10, 0, 1, 0.1, 0]])
    actions.extend(
        [
            [0, 0, 0, 48000, 0.2, 0],
            [0, 6, 0, 1200, 0, 0],
            [0, 8, 0, 0 if scope == 1 else -1, 0 if scope == 2 else -1, 0],
            [0, 7, 0, 1, context, 0],
            [0, 7, 1, 1, context, 0],
            [1700, 7, 0, 0.4, context, 0],
            [1700, 7, 1, 0.4, context, 0],
        ]
    )
    runtime.submit(source, np.asarray(actions, dtype=np.float64))
    actual = np.empty((48000, 1))
    runtime.process_into(actual[:1901])
    saved = runtime.snapshot()
    runtime.submit(source, np.array([[36000 - 1901, 2, 0, 0, 0, 0]], dtype=float))
    runtime.process_into(actual[1901:])

    frames = np.arange(48000)
    initial = 0.1 if scope else 0.25
    control = initial + (1 - initial) * np.minimum(frames / 2400.5, 1)
    control[1700:] = control[1700] + (0.4 - control[1700]) * np.minimum(
        np.arange(48000 - 1700) / 2400.5, 1
    )
    if interpolation == 0:
        gain = np.interp(control, [0, 0.5, 1], [0.1, 0.75, 1])
    elif interpolation == 1:
        gain = np.where(control < 0.5, 0.1, 0.75)
    else:
        gain = np.exp(np.interp(control, [0, 0.5, 1], np.log([0.1, 0.75, 1])))
    position = np.zeros(48000)
    position[1201:] = np.cumsum(np.exp2(control[1200:-1]))
    expected = (position / 192000 * 0.2 * 0.5 * gain)[:, None]
    expected[36000:] = 0
    check_audio(tmp_path / "native-sample-controls.wav", actual, expected)
    assert runtime.active_slots(source) == [False]
    assert runtime.active_contexts(source) == [scope == 1]

    runtime.restore(saved)
    replay = np.empty((48000 - 1901, 1))
    for start in range(1901, 48000, 997):
        end = min(start + 997, 48000)
        if start <= 36000 < end:
            runtime.submit(
                source, np.array([[36000 - start, 2, 0, 0, 0, 0]], dtype=float)
            )
        runtime.process_into(replay[start - 1901 : end - 1901])
    np.testing.assert_array_equal(replay, actual[1901:])

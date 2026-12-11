from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import ControlChange, Release
from ufor.instrument_trace import RetirementCause, VoiceRetirement
from ufor.samples import instrument, processing, trace

from enge import live, sample_instrument


def test_sample_eq_tracks_control_ramp_through_snapshot_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rate, change, duration = 48_000, 12_000, 480
    raw = sample_score(frames=rate).model_dump(mode="json")
    settings = raw["body"]["settings"]
    band = processing.EqualizerBand(
        name="tone",
        frequency_hz=1500,
        gain_db=0,
        bandwidth_octaves=1,
        response=processing.EqualizerResponse.low_shelf,
    )
    settings["controls"] = {"tone": {"default": 0}}
    settings["processing"] = {"equalizer": [band.model_dump(mode="json")]}
    settings["bindings"] = [
        {"name": "tone", "kind": "control", "control": "tone", "smoothing": "0.01"},
        {"name": "strike", "kind": "velocity"},
    ]
    parameters = []
    routes = []
    for field, unit, base, amount in (
        ("frequency_hz", "hz", 1500, 1500),
        ("gain_db", "db", 0, 9),
        ("bandwidth_octaves", "ratio", 1, 0.75),
    ):
        target = {"name": "eq-tone", "parameter": field}
        parameters.append(
            {
                "target": target,
                "unit": unit,
                "scope": "voice",
                "minimum": base,
                "maximum": base + amount + (4 if field == "gain_db" else 0),
                "default": base,
            }
        )
        routes.append(
            {
                "target": target,
                "source": "tone",
                "name": field,
                "operation": "add",
                "unit": unit,
                "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": amount}],
            }
        )
    routes.append(
        {
            "target": {"name": "eq-tone", "parameter": "gain_db"},
            "source": "strike",
            "name": "strike-gain",
            "operation": "add",
            "unit": "db",
            "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 4}],
        }
    )
    settings["modulation"] = {
        "sources": [
            {"name": "tone", "scope": "instrument", "minimum": 0, "maximum": 1},
            {"name": "strike", "scope": "voice", "minimum": 0, "maximum": 1},
        ],
        "parameters": parameters,
        "routes": routes,
    }
    document = instrument.SampleInstrumentScore.model_validate(raw)
    source = 0.1 * np.sin(2 * np.pi * 630 * np.arange(rate) / rate)
    prepared = sample_instrument.prepare(
        document, {"asset": np.column_stack((source, np.zeros(rate)))}
    )
    events = [
        onset(pitch=440).model_copy(update={"controls": {}, "velocity": 0.5}),
        ControlChange(
            tick=change, ordinal=0, control="tone", scope="instrument", value=1
        ),
    ]
    actions = sample_instrument.prepare_trace(document.body, events, seed=0).actions
    # Evaluate an independent difference equation at the prescribed ramp positions.
    coeffs = [
        band.biquad_coefficients(
            rate,
            frequency_hz=1500 + 1500 * i / duration,
            gain_db=2 + 9 * i / duration,
            width=1 + 0.75 * i / duration,
        )
        for i in range(duration + 1)
    ]
    mono = np.empty(rate)
    x1 = x2 = y1 = y2 = 0.0
    # The renderer uses transposed direct form II. For changing coefficients
    # its delay registers retain the products computed with earlier settings.
    for i, x in enumerate(source):
        c = coeffs[min(duration, max(0, i - change))]
        y = c.b0 * x + x1 - y1
        x1, x2 = c.b1 * x + x2, c.b2 * x
        y1, y2 = c.a1 * y + y2, c.a2 * y
        mono[i] = y
    expected = np.column_stack((mono, 0.25 * mono))

    def unexpected_python_coefficients(*args: object) -> None:
        pytest.fail("Native sampler resolved EQ coefficients in Python")

    for backend in ("numpy", "native"):
        with monkeypatch.context() as patch:
            if backend == "native":
                patch.setattr(
                    sample_instrument,
                    "_equalizer_coefficients",
                    unexpected_python_coefficients,
                )
            renderer = sample_instrument.OfflineSampler(prepared, backend)
            check_audio(
                tmp_path / f"{backend}-cc-eq.wav",
                renderer.advance(actions, 0, rate),
                expected,
            )

    live_engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared, voices=1)}, rate
    )
    split = change + 161
    output = np.empty_like(expected)
    live_engine.advance_into({"sample": actions}, [], 0, split, output[:split])
    snapshot = live_engine.snapshot()
    live_engine.advance_into({"sample": []}, [], split, rate, output[split:])
    check_audio(tmp_path / "live-cc-eq.wav", output, expected)
    live_engine.restore(snapshot)
    replay = np.empty_like(output[split:])
    live_engine.advance_into({"sample": []}, [], split, rate, replay)
    np.testing.assert_array_equal(replay, output[split:])


def test_sample_eq_latches_per_voice_and_survives_live_restore(tmp_path: Path) -> None:
    rate = 48_000
    frames = 12_000
    raw = sample_score(frames=frames).model_dump(mode="json")
    common = raw["body"]["settings"]
    slot = raw["body"]["slots"][0]
    scopes = (
        (common, "low_shelf", "gain_db", "db", 3, -6, 3, -9),
        (slot, "high_shelf", "frequency_hz", "hz", 1500, 1500, 4500, 3000),
    )
    for settings, response, field, unit, base, lower, upper, depth in scopes:
        settings["processing"] = {
            "equalizer": [
                {
                    "name": "tone",
                    "response": response,
                    "frequency_hz": 1500,
                    "gain_db": 3,
                    "bandwidth_octaves": 1.5,
                }
            ]
        }
        target = {"name": "eq-tone", "parameter": field}
        settings["bindings"] = [{"name": "strike", "kind": "velocity"}]
        settings["modulation"] = {
            "sources": [
                {"name": "strike", "scope": "voice", "minimum": 0, "maximum": 1}
            ],
            "parameters": [
                {
                    "target": target,
                    "unit": unit,
                    "scope": "voice",
                    "minimum": lower,
                    "maximum": upper,
                    "default": base,
                }
            ],
            "routes": [
                {
                    "name": "strike",
                    "source": "strike",
                    "target": target,
                    "unit": unit,
                    "operation": "add",
                    "points": [
                        {"input": 0, "amount": 0},
                        {"input": 1, "amount": depth},
                    ],
                }
            ],
        }
    document = instrument.SampleInstrumentScore.model_validate(raw)
    time = np.arange(frames) / rate
    assets = {
        "asset": np.column_stack(
            [
                0.1 * np.sin(2 * np.pi * 590 * time),
                0.1 * np.cos(2 * np.pi * 3400 * time),
            ]
        )
    }
    prepared = sample_instrument.prepare(document, assets)
    strikes = [(0, 0.75), (6000, 0.25), (14000, 0.0)]
    events = [
        onset(t, f"strike-{i}", pitch=440).model_copy(
            update={"controls": {}, "velocity": v}
        )
        for i, (t, v) in enumerate(strikes)
    ]
    actions = sample_instrument.prepare_trace(document.body, events, seed=0).actions
    expected = np.zeros((rate, 2))
    for event in events:
        static = deepcopy(raw)
        for settings, (_, _, field, _, base, _, _, depth) in zip(
            (static["body"]["settings"], static["body"]["slots"][0]),
            scopes,
            strict=True,
        ):
            settings.pop("modulation")
            settings.pop("bindings")
            settings["processing"]["equalizer"][0][field] = (
                base + event.velocity * depth
            )
        score = instrument.SampleInstrumentScore.model_validate(static)
        voice_actions = sample_instrument.prepare_trace(
            score.body, [event.model_copy(update={"tick": 0})], seed=0
        ).actions
        reference = sample_instrument.OfflineSampler(
            sample_instrument.prepare(score, assets)
        )
        expected[event.tick : event.tick + frames] += reference.advance(
            voice_actions, 0, frames
        )

    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        check_audio(
            tmp_path / f"{backend}-latched-eq.wav",
            renderer.advance(actions, 0, rate),
            expected,
        )

    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared, voices=2)}, rate
    )
    split = 13_000
    output = np.empty_like(expected)
    engine.advance_into(
        {"sample": [a for a in actions if a.tick < split]}, [], 0, split, output[:split]
    )
    snapshot = engine.snapshot()
    rest = {"sample": [a for a in actions if a.tick >= split]}
    engine.advance_into(rest, [], split, rate, output[split:])
    check_audio(tmp_path / "native-live-latched-eq.wav", output, expected)
    engine.restore(snapshot)
    replay = np.empty_like(output[split:])
    engine.advance_into(rest, [], split, rate, replay)
    np.testing.assert_array_equal(replay, output[split:])


def test_native_sample_filter_rejects_cutoff_outside_authored_bounds(
    tmp_path: Path,
) -> None:
    raw = sample_score().model_dump(mode="json")
    raw["body"]["settings"] = {
        "controls": {"cutoff": {"default": 0}},
        "processing": {
            "filters": [
                {
                    "name": "tone",
                    "response": "lowpass",
                    "cutoff_hz": 500,
                    "boundary": "error",
                }
            ]
        },
        "bindings": [
            {"name": "cutoff", "kind": "control", "control": "cutoff", "smoothing": "0"}
        ],
        "modulation": {
            "sources": [
                {"name": "cutoff", "scope": "instrument", "minimum": 0, "maximum": 1}
            ],
            "parameters": [
                {
                    "target": {"name": "filter-tone", "parameter": "cutoff_hz"},
                    "unit": "hz",
                    "scope": "voice",
                    "minimum": 1,
                    "maximum": 50000,
                    "default": 500,
                }
            ],
            "routes": [
                {
                    "name": "cutoff",
                    "source": "cutoff",
                    "target": {"name": "filter-tone", "parameter": "cutoff_hz"},
                    "unit": "hz",
                    "operation": "add",
                    "points": [
                        {"input": 0, "amount": 0},
                        {"input": 1, "amount": 48000},
                    ],
                }
            ],
        },
    }
    document = instrument.SampleInstrumentScore.model_validate(raw)
    definition = sample_instrument.prepare(
        document, {"asset": np.full((96000, 2), 0.1)}
    )
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=440).model_copy(update={"controls": {}}),
            ControlChange(
                tick=48000, ordinal=0, control="cutoff", value=1, scope="instrument"
            ),
        ],
        seed=0,
    ).actions
    reference = sample_instrument.OfflineSampler(definition)
    before = [a for a in actions if a.tick < 48000]
    expected = reference.advance(before, 0, 48000)
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(definition)}, 48000
    )
    actual = np.empty_like(expected)
    engine.advance_into({"sample": before}, [], 0, 48000, actual)
    check_audio(tmp_path / "sample-filter-boundary.wav", actual, expected)
    after = [a for a in actions if a.tick >= 48000]
    with pytest.raises(ValueError, match="cutoff/Q"):
        reference.advance(after, 48000, 48001)
    with pytest.raises(ValueError, match="cutoff/Q"):
        engine.advance_into({"sample": after}, [], 48000, 48001, np.empty((1, 2)))


@pytest.mark.parametrize("order", ["before_amplitude", "after_amplitude"])
@pytest.mark.parametrize("response", ["lowpass", "highpass", "bandpass", "notch"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_native_sample_filters_preserve_channels_voice_reuse_and_snapshots(
    tmp_path: Path, order: str, response: str, dynamic: bool
) -> None:
    asset_frames = 6000
    raw = sample_score(frames=asset_frames).model_dump(mode="json")
    raw["body"]["settings"] = {
        "controls": {"expression": {"default": 0.25}},
        "processing": {
            "volume_db": -3,
            "filter_order": order,
            "filters": [{"name": "common", "response": "highpass", "cutoff_hz": 80}],
        },
        "envelope": {
            "segments": [{"duration": "0.008 s", "to": 1}],
            "release": [{"duration": "0.025 s", "to": 0}],
        },
    }
    raw["body"]["slots"][0]["processing"] = {
        "volume_db": -2,
        "filter_order": order,
        "filters": [
            {
                "name": "slot",
                "response": response,
                "cutoff_hz": 1320,
                "q": 0.8,
                "stages": 2,
            }
        ],
    }
    raw["body"]["slots"][0]["crossfades"] = [
        {
            "input": "control",
            "control": "expression",
            "scope": "instrument",
            "start": 0.2,
            "end": 0.8,
            "direction": "in",
            "curve": "equal_power",
            "smoothing_seconds": 0.005,
        }
    ]
    if dynamic:
        for settings, name, scope in [
            (raw["body"]["settings"], "common", "instrument"),
            (raw["body"]["slots"][0], "slot", "trigger"),
        ]:
            settings["processing"]["filters"][0]["boundary"] = "clamp"
            settings["processing"]["filters"][0]["minimum_hz"] = 20
            settings["processing"]["filters"][0]["cutoff_hz"] = 1
            settings["processing"]["filters"][0]["q"] = 1
            settings["bindings"] = [
                {"name": n, "kind": "control", "control": "expression", "smoothing": s}
                for n, s in [("cutoff", "0.006"), ("resonance", "0.0014")]
            ]
            settings["modulation"] = {
                "sources": [
                    {"name": n, "scope": scope, "minimum": 0, "maximum": 1}
                    for n in ("cutoff", "resonance")
                ],
                "parameters": [
                    {
                        "target": {"name": f"filter-{name}", "parameter": p},
                        "unit": u,
                        "scope": "voice",
                        "minimum": lo,
                        "maximum": hi,
                        "default": d,
                    }
                    for p, u, lo, hi, d in [
                        ("cutoff_hz", "hz", 0.1, 60000, 1),
                        ("q", "ratio", 0.01, 10, 1),
                    ]
                ],
                "routes": [
                    {
                        "name": n,
                        "source": n,
                        "target": {"name": f"filter-{name}", "parameter": p},
                        "unit": u,
                        "operation": op,
                        "points": [
                            {"input": 0, "amount": lo},
                            {"input": 1, "amount": hi},
                        ],
                    }
                    for n, p, u, op, lo, hi in [
                        ("cutoff", "cutoff_hz", "hz", "add", -0.5, 30000),
                        ("resonance", "q", "ratio", "multiply", 0.1, 2.5),
                    ]
                ],
            }
            settings["bindings"].append({"name": "note-key", "kind": "key"})
            settings["modulation"]["sources"].append(
                {"name": "note-key", "scope": "voice", "minimum": 0, "maximum": 127}
            )
            settings["modulation"]["routes"].append(
                {
                    "name": "key-q",
                    "source": "note-key",
                    "target": {"name": f"filter-{name}", "parameter": "q"},
                    "unit": "ratio",
                    "operation": "multiply",
                    "points": [
                        {"input": 0, "amount": 0.5},
                        {"input": 127, "amount": 2},
                    ],
                }
            )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    time = np.arange(asset_frames) / 48000
    definition = sample_instrument.prepare(
        document,
        {
            "asset": np.column_stack(
                [
                    0.1 * np.sin(2 * np.pi * 440 * time),
                    0.2 * np.cos(2 * np.pi * 1130 * time),
                ]
            )
        },
    )
    third_onset = 2400
    events = [
        onset(t, n, pitch=440).model_copy(update={"controls": {}})
        for t, n in [(0, "first"), (800, "second"), (third_onset, "third")]
    ]
    events.extend(
        [
            ControlChange(
                tick=2500, ordinal=0, control="expression", value=1, scope="instrument"
            ),
            *[
                ControlChange(
                    tick=t,
                    ordinal=0,
                    control="expression",
                    value=v,
                    scope="trigger",
                    part="main",
                    trigger_id="second",
                )
                for t, v in [(1100, 0), (3200, 1)]
            ],
            Release(tick=1200, ordinal=0, part="main", trigger_id="first"),
            Release(tick=3600, ordinal=0, part="main", trigger_id="second"),
        ]
    )
    actions = trace.prepare(document.body, events, seed=0).actions
    actions.append(
        VoiceRetirement(
            tick=1600,
            ordinal=0,
            voice_id=next(
                a.voice_id
                for a in actions
                if isinstance(a, trace.VoiceStart) and a.trigger_id == "first"
            ),
            cause=RetirementCause.choke,
            action="stop",
        )
    )
    expected = sample_instrument.OfflineSampler(definition).advance(actions, 0, 48000)
    source = sample_instrument.PersistentSampler(definition, voices=2)
    engine = live.NativeLiveEngine({"sample": source}, 48000)
    actual = np.empty((48000, 2))
    split = 2601
    engine.advance_into(
        {"sample": [a for a in actions if a.tick < split]}, [], 0, split, actual[:split]
    )
    saved = engine.snapshot()
    later = [a for a in actions if a.tick >= split]
    engine.advance_into({"sample": later}, [], split, 48000, actual[split:])
    check_audio(tmp_path / "native-sample-filters.wav", actual, expected)
    natural_end = third_onset + asset_frames
    assert not np.any(actual[natural_end:])
    assert not source.native_voices
    engine.restore(saved)
    replay_end = natural_end + 997
    replay = np.empty_like(actual[split:replay_end])
    for start in range(split, replay_end, 997):
        end = min(replay_end, start + 997)
        engine.advance_into(
            {"sample": [a for a in later if start <= a.tick < end]},
            [],
            start,
            end,
            replay[start - split : end - split],
        )
    np.testing.assert_array_equal(replay, actual[split:replay_end])
    assert not source.native_voices

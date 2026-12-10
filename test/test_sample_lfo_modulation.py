from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import change, onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import KeyPressure, Release
from ufor.samples import instrument

from enge import live, sample_instrument


@pytest.mark.parametrize("backend", ["numpy", "native", "live"])
@pytest.mark.parametrize("location", ["instrument", "slot"])
def test_live_lfo_modulation_preserves_phase_and_onset_through_restore(
    tmp_path: Path, backend: Literal["numpy", "native", "live"], location: str
) -> None:
    rate = 48000
    audible = 4800
    raw = sample_score(frames=audible).model_dump(mode="json")
    raw["body"]["settings"]["controls"] = {"speed": {}, "amount": {}}
    raw["body"]["settings"]["key_pressure_control"] = "amount"
    raw["inputs"][0]["stream"]["kinds"].append("key_pressure")
    rate_target = {"name": "envelfo-motion", "parameter": "rate"}
    depth_target = {"name": "envelfo-motion", "parameter": "depth"}
    amplitude_target = {"name": "processing", "parameter": "amplitude"}
    settings = (
        raw["body"]["settings"] if location == "instrument" else raw["body"]["slots"][0]
    )
    settings.update(
        envelfos={
            "motion": {
                "kind": "lfo",
                "scope": "voice",
                "shape": "triangle",
                "rate": 240,
                "phase": "1/8",
                "center": 0.25,
                "depth": 0.25,
                "delay": "1/400 s",
                "fade_in": "1/100 s",
            }
        },
        bindings=[
            {
                "kind": "control",
                "name": "speed",
                "control": "speed",
                "smoothing": "1/6000 s",
            },
            {"kind": "control", "name": "amount", "control": "amount", "smoothing": 0},
            {"kind": "envelfo", "name": "motion", "reference": "motion"},
        ],
        modulation={
            "sources": [
                {"name": "speed", "scope": "part", "minimum": 0, "maximum": 1},
                {"name": "amount", "scope": "trigger", "minimum": 0, "maximum": 1},
                {"name": "motion", "scope": "voice", "minimum": -1, "maximum": 1},
            ],
            "parameters": [
                {
                    "target": target,
                    "unit": unit,
                    "scope": "voice",
                    "minimum": 0,
                    "maximum": maximum,
                    "default": default,
                }
                for target, unit, maximum, default in (
                    (rate_target, "hz", 240, 240),
                    (depth_target, "ratio", 0.25, 0.25),
                    (amplitude_target, "ratio", 1, 1),
                )
            ],
            "routes": [
                {
                    "name": name,
                    "source": name,
                    "target": target,
                    "unit": unit,
                    "operation": operation,
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": end}],
                }
                for name, target, unit, operation, end in (
                    ("speed", rate_target, "hz", "add", -240),
                    ("amount", depth_target, "ratio", "add", -0.25),
                    ("motion", amplitude_target, "ratio", "multiply", 1),
                )
            ]
            + [
                {
                    "name": "motion-again",
                    "source": "motion",
                    "target": amplitude_target,
                    "unit": "ratio",
                    "operation": "multiply",
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
                }
            ],
        },
    )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(
        document, {"asset": np.tile([0.2, 0.1], (audible, 1))}
    )
    notes = [
        (0, 0, "first", "main", 69),
        (181, 0, "overlap-before", "main", 69),
        (181, 2, "overlap-after", "main", 69),
        (181, 3, "other-key", "main", 70),
        (181, 4, "other-part", "other", 69),
    ]
    events = [
        *(
            onset(t, n, p, pitch=440).model_copy(
                update={"ordinal": o, "key": k, "controls": {}}
            )
            for t, o, n, p, k in notes
        ),
        change(53, 1, "speed", scope="part"),
        KeyPressure(tick=181, ordinal=1, part="main", key=69, value=1),
        change(299, 0, "speed", scope="part"),
        KeyPressure(tick=389, ordinal=0, part="main", key=69, value=0),
    ]
    actions = sample_instrument.prepare_trace(
        prepared,
        sorted(events, key=lambda e: (e.tick, e.ordinal)),
        seed=0,
    ).actions
    actual = np.empty((rate, 2))
    replay = np.empty_like(actual)
    if backend == "live":
        engine = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared)}, 8192
        )

        def render(output: np.ndarray, start: int, end: int) -> None:
            selected = [a for a in actions if start <= a.tick < end]
            engine.advance_into({"sample": selected}, [], start, end, output[start:end])

        snapshot, restore = engine.snapshot, engine.restore
    else:
        sampler = sample_instrument.OfflineSampler(prepared, backend)

        def render(output: np.ndarray, start: int, end: int) -> None:
            selected = [a for a in actions if start <= a.tick < end]
            output[start:end] = sampler.advance(selected, start, end)

        def snapshot() -> sample_instrument.SamplerSnapshot:
            return sample_instrument.SamplerSnapshot.model_validate_json(
                sampler.snapshot().model_dump_json()
            )

        restore = sampler.restore

    render(actual, 0, 57)
    saved = snapshot()
    for start, end in pairwise(
        [57, 181, 182, 250, 389, 809, *range(4096, rate, 4096), rate]
    ):
        render(actual, start, end)
        if end == 250:
            mid_fade = snapshot()
    restore(saved)
    for start, end in pairwise([57, 58, 61, 201, *range(997, rate, 997), rate]):
        render(replay, start, end)
    np.testing.assert_allclose(replay[57:], actual[57:], rtol=0, atol=2e-12)
    restore(mid_fade)
    for start, end in pairwise([250, 251, *range(8189, rate, 8189), rate]):
        render(replay, start, end)
    np.testing.assert_allclose(replay[250:], actual[250:], rtol=0, atol=2e-12)

    expected = np.zeros_like(actual)
    age = np.arange(audible)
    weight = np.clip((age - 120) / 480, 0, 1)
    for onset_frame, _, _, part, key in notes:
        frame = onset_frame + age
        pressure = np.clip((frame - 53) / 8, 0, 1) - np.clip((frame - 299) / 8, 0, 1)
        hz = 240 * (1 - pressure) if part == "main" else np.full(audible, 240)
        phase = (0.125 + np.r_[0, np.cumsum(hz[:-1] / rate)]) % 1
        depth = (
            np.where((frame >= 181) & (frame < 389), 0.0, 0.25)
            if (part, key) == ("main", 69)
            else 0.25
        )
        wave = 1 - 4 * np.abs(phase - 0.5)
        gain = 1 + weight * (0.25 + depth * wave - 1)
        expected[onset_frame : onset_frame + audible] += gain[:, None] ** 2 * [
            0.2,
            0.15,
        ]
    check_audio(tmp_path / f"live-lfo-{location}-{backend}.wav", actual, expected)


@pytest.mark.parametrize("backend", ["numpy", "native", "live"])
@pytest.mark.parametrize("location", ["instrument", "slot"])
def test_shared_lfo_applies_independent_pitch_and_volume_depths(
    tmp_path: Path, backend: Literal["numpy", "native", "live"], location: str
) -> None:
    rate = 48_000
    raw = sample_score(frames=2 * rate).model_dump(mode="json")
    body = raw["body"]
    body["settings"]["controls"] = {"pitch": {}, "volume": {}}
    settings = body["settings"] if location == "instrument" else body["slots"][0]
    pitch = {"name": "processing", "parameter": "tuning_cents"}
    amplitude = {"name": "processing", "parameter": "amplitude"}
    pitch_depth = {"name": "route-pitch", "parameter": "depth"}
    volume_depth = {"name": "route-volume", "parameter": "depth"}
    settings.update(
        envelfos={
            "motion": {
                "kind": "lfo",
                "scope": "voice",
                "shape": "triangle",
                "rate": 240,
                "phase": "1/8",
                "fade_in": "1/200 s",
            }
        },
        bindings=[
            {
                "kind": "control",
                "name": name,
                "control": name,
                "smoothing": smoothing,
            }
            for name, smoothing in (("pitch", "1/6000 s"), ("volume", "1/12000 s"))
        ]
        + [{"kind": "envelfo", "name": "motion", "reference": "motion"}],
        modulation={
            "sources": [
                {"name": "pitch", "scope": "part", "minimum": 0, "maximum": 1},
                {"name": "volume", "scope": "part", "minimum": 0, "maximum": 1},
                {"name": "motion", "scope": "voice", "minimum": -1, "maximum": 1},
            ],
            "parameters": [
                {
                    "target": target,
                    "unit": unit,
                    "scope": "voice",
                    "minimum": minimum,
                    "maximum": maximum,
                    "default": default,
                }
                for target, unit, minimum, maximum, default in (
                    (pitch, "cents", -150, 150, 0),
                    (amplitude, "ratio", 0, 2, 1),
                    (pitch_depth, "ratio", -0.5, 0.5, -0.5),
                    (volume_depth, "ratio", 0, 1, 0),
                )
            ],
            "routes": [
                {
                    "name": name,
                    "source": source,
                    "target": target,
                    "unit": unit,
                    "operation": operation,
                    "interpolation": interpolation,
                    "points": [{"input": x, "amount": y} for x, y in points],
                }
                for name, source, target, unit, operation, interpolation, points in (
                    (
                        "pitch",
                        "motion",
                        pitch,
                        "cents",
                        "add",
                        "linear",
                        [(-1, -150), (1, 150)],
                    ),
                    (
                        "volume",
                        "motion",
                        amplitude,
                        "ratio",
                        "multiply",
                        "exponential",
                        [(-1, 10 ** (-6 / 20)), (1, 10 ** (6 / 20))],
                    ),
                    (
                        "pitch-control",
                        "pitch",
                        pitch_depth,
                        "ratio",
                        "add",
                        "linear",
                        [(0, 0), (1, 1)],
                    ),
                    (
                        "volume-control",
                        "volume",
                        volume_depth,
                        "ratio",
                        "add",
                        "linear",
                        [(0, 0), (1, 1)],
                    ),
                )
            ],
        },
    )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    frames = np.arange(2 * rate)
    decoded = np.column_stack((0.125 + frames / (4 * rate), np.full(2 * rate, 0.125)))
    prepared = sample_instrument.prepare(document, {"asset": decoded})
    actions = sample_instrument.prepare_trace(
        prepared,
        [
            onset(pitch=440).model_copy(update={"controls": {}}),
            change(73, 1, "pitch", scope="part"),
            change(201, 1, "volume", scope="part"),
            change(391, 0, "pitch", scope="part"),
            change(507, 0, "volume", scope="part"),
        ],
        seed=0,
    ).actions
    actual = np.empty((rate, 2))
    replay = np.empty_like(actual)
    if backend == "live":
        engine = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared)}, 8192
        )

        def render(output: np.ndarray, start: int, end: int) -> None:
            selected = [a for a in actions if start <= a.tick < end]
            engine.advance_into({"sample": selected}, [], start, end, output[start:end])

        snapshot, restore = engine.snapshot, engine.restore
    else:
        sampler = sample_instrument.OfflineSampler(prepared, backend)

        def render(output: np.ndarray, start: int, end: int) -> None:
            selected = [a for a in actions if start <= a.tick < end]
            output[start:end] = sampler.advance(selected, start, end)

        def snapshot() -> sample_instrument.SamplerSnapshot:
            return sample_instrument.SamplerSnapshot.model_validate_json(
                sampler.snapshot().model_dump_json()
            )

        restore = sampler.restore

    split = 203
    render(actual, 0, split)
    saved = snapshot()
    for start, end in pairwise([split, *range(4096, rate, 4096), rate]):
        render(actual, start, end)
    restore(saved)
    render(replay, split, 1024)
    np.testing.assert_allclose(
        replay[split:1024], actual[split:1024], rtol=0, atol=2e-12
    )

    frame = frames[:rate]
    phase = (0.125 + frame / 200) % 1
    wave = 1 - 4 * np.abs(phase - 0.5)
    weight = np.minimum(frame / 240, 1)
    pitch_scale = (
        np.clip((frame - 73) / 8, 0, 1) - np.clip((frame - 391) / 8, 0, 1) - 0.5
    )
    volume_scale = np.clip((frame - 201) / 4, 0, 1) - np.clip((frame - 507) / 4, 0, 1)
    steps = np.exp2(150 * wave * pitch_scale * weight / 1200)
    positions = np.r_[0, np.cumsum(steps[:-1])]
    signal = 0.125 + positions / (4 * rate)
    gain = 1 + weight * (np.power(10, 6 * wave * volume_scale / 20) - 1)
    expected = gain[:, None] * np.column_stack((signal, 0.25 * signal + 0.125))
    check_audio(tmp_path / f"route-depth-{location}-{backend}.wav", actual, expected)


@pytest.mark.parametrize(
    ("depth_operation", "default_depth"), [("add", 0.0), ("multiply", 0.5)]
)
@pytest.mark.parametrize("timing", ["event", "continuous", "stepped", "seeded"])
def test_envelope_route_depth_tracks_controls_through_release(
    tmp_path: Path,
    depth_operation: Literal["add", "multiply"],
    default_depth: float,
    timing: Literal["event", "continuous", "stepped", "seeded"],
) -> None:
    rate = 48_000
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["body"]["settings"]["controls"] = {"amount": {}}
    slot = raw["body"]["slots"][0]
    amplitude = {"name": "processing", "parameter": "amplitude"}
    depth = {"name": "route-shape", "parameter": "depth"}
    slot.update(
        envelope={
            "initial": 1,
            "segments": [{"duration": 0, "to": 1}],
            "release": [{"duration": "1/5 s", "to": 0}],
        },
        envelfos={
            "shape": {
                "kind": "envelope",
                "initial": 0.75,
                "segments": [{"duration": 0, "to": 0.75}],
                "release": [{"duration": "1/10 s", "to": 0}],
            }
        },
        bindings=[
            {
                "kind": "envelfo",
                "name": "shape",
                "reference": "shape",
                "release_timing": "voice",
            },
            {"kind": "control", "name": "amount", "control": "amount", "smoothing": 0},
        ],
        modulation={
            "sources": [
                {"name": "shape", "scope": "voice", "minimum": 0, "maximum": 1},
                {"name": "amount", "scope": "part", "minimum": 0, "maximum": 1},
            ],
            "parameters": [
                {
                    "target": amplitude,
                    "unit": "ratio",
                    "scope": "voice",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 1,
                },
                {
                    "target": depth,
                    "unit": "ratio",
                    "scope": "voice",
                    "minimum": 0,
                    "maximum": 1,
                    "default": default_depth,
                },
            ],
            "routes": [
                {
                    "name": name,
                    "source": source,
                    "target": target,
                    "operation": operation,
                    "unit": "ratio",
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 1}],
                }
                for name, source, target, operation in (
                    ("shape", "shape", amplitude, "multiply"),
                    ("depth", "amount", depth, depth_operation),
                )
            ],
        },
    )
    callback = timing != "event"
    tolerance = 1e-6 if timing == "seeded" else 2e-7 if callback else 1e-10
    seed = 0.25 if timing == "seeded" else 0.0
    smooth_frames = 480 if timing == "seeded" else 48
    if callback:
        slot["bindings"][1].update(
            smoothing="1/100 s" if timing == "seeded" else "1/1000 s",
            callback={
                "points": [0, 0.25, 1],
                "step": 0.25 if timing == "stepped" else 0,
                "initial": seed if timing == "seeded" else None,
            },
        )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, {"asset": np.full((rate, 2), 0.125)})
    note_on = 1038 if callback else 0
    if timing == "seeded":
        note_on = 270
    release, change_in_release = 2000, 3080 if callback else 3001
    actions = sample_instrument.prepare_trace(
        prepared,
        [
            onset(pitch=440).model_copy(update={"tick": note_on, "controls": {}}),
            change(1000, 0.5, "amount", scope="part"),
            Release(tick=release, ordinal=0, part="main", trigger_id="note"),
            change(change_in_release, 1, "amount", scope="part"),
        ],
        seed=0,
    ).actions
    frames = np.arange(rate)
    elapsed_release = np.maximum(0, frames - release)
    shape = 0.75 * np.maximum(0, 1 - elapsed_release / (rate // 10))
    main = np.where(
        frames >= note_on, np.maximum(0, 1 - elapsed_release / (rate // 5)), 0
    )
    amount = np.where(frames >= change_in_release, 1, np.where(frames >= 1000, 0.5, 0))
    if callback:
        targets = np.zeros(rate)
        first = 1000 // 257 * 257
        second = change_in_release // 257 * 257
        if timing == "stepped":
            step_frames = (change_in_release - second) // 3
            targets[1000:] = 0.25
            targets[second + step_frames :] = 0.5
            targets[second + 2 * step_frames :] = 0.75
            targets[second + 3 * step_frames :] = 1
        else:
            targets = np.interp(
                frames, [first, 1000, second, change_in_release], [0, 0.25, 0.25, 1]
            )
            # The pinned ramp retains the rounded endpoint until the next
            # callback, when the held controller value can retarget smoothing.
            for start, tick, initial, target in (
                (first, 1000, 0.0, 0.25),
                (second, change_in_release, 0.25, 1.0),
            ):
                prefix, remainder = divmod(tick - start, 16)
                step = np.float32((target - initial) / (tick - start))
                endpoint = np.float32(initial + 16 * prefix * float(step))
                for _ in range(remainder):
                    endpoint += step
                targets[tick : start + 257] = endpoint
        current = endpoint = seed
        speed = 0.0
        for start in range(0, rate, 257):
            end = min(start + 257, rate)
            for group in range(start, end, 16):
                last = min(group + 16, end)
                target = targets[last - 1]
                if target != endpoint:
                    speed = (target - current) / max(smooth_frames, last - group)
                    endpoint = target
                for index in range(group, last):
                    current = (
                        min(endpoint, current + speed)
                        if speed > 0
                        else max(endpoint, current + speed)
                    )
                    amount[index] = current
    if depth_operation == "multiply":
        amount *= default_depth
    expected = (shape * main * amount)[:, None] * np.array([0.125, 0.15625])
    for backend in ("numpy", "native"):
        player = sample_instrument.OfflineSampler(prepared, backend)
        if callback:
            actual = np.empty_like(expected)
            for start in range(0, rate, 257):
                end = min(start + 257, rate)
                batch = [a for a in actions if start <= a.tick < end]
                if start <= change_in_release < end:
                    split = start + 35
                    actual[start:split] = player.advance(
                        batch, start, split, callback_end=end
                    )
                    snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
                        player.snapshot().model_dump_json()
                    )
                    actual[split:end] = player.advance([], split, end)
                    player = sample_instrument.OfflineSampler(prepared, backend)
                    player.restore(snapshot)
                    np.testing.assert_array_equal(
                        player.advance([], split, end), actual[split:end]
                    )
                else:
                    actual[start:end] = player.advance(
                        batch, start, end, callback_end=end
                    )
        else:
            actual = player.advance(actions, 0, rate)
        # The reference trajectory uses float64 arithmetic; the controller
        # profile accumulates in float32.
        check_audio(
            tmp_path / f"envelope-depth-{backend}.wav",
            actual,
            expected,
            atol=tolerance,
        )

    if callback:
        engine = live.NativeLiveEngine(
            {"sample": sample_instrument.PersistentSampler(prepared)}, 257
        )
        actual = np.empty_like(expected)
        replay_after = {1000 // 257 * 257 + 257, change_in_release // 257 * 257 + 257}
        if timing == "seeded":
            replay_after.add(257)
        for start in range(0, rate, 257):
            end = min(start + 257, rate)
            queued = {"sample": [a for a in actions if start <= a.tick < end]}
            saved = engine.snapshot() if start in replay_after else None
            engine.advance_into(queued, [], start, end, actual[start:end])
            if saved is not None:
                engine.restore(saved)
                replay = np.empty_like(actual[start:end])
                engine.advance_into(queued, [], start, end, replay)
                np.testing.assert_array_equal(replay, actual[start:end])
        check_audio(
            tmp_path / "envelope-depth-live.wav", actual, expected, atol=tolerance
        )
        return
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    split = release + 193
    first = [a for a in actions if a.tick < split]
    second = [a for a in actions if a.tick >= split]
    actual = np.empty_like(expected)
    engine.advance_into({"sample": first}, [], 0, split, actual[:split])
    saved = engine.snapshot()
    engine.advance_into({"sample": second}, [], split, rate, actual[split:])
    check_audio(tmp_path / "envelope-depth-live.wav", actual, expected)
    engine.restore(saved)
    replay = np.empty_like(actual[split:])
    engine.advance_into({"sample": second}, [], split, rate, replay)
    np.testing.assert_array_equal(replay, actual[split:])

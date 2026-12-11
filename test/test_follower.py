from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects
from ufor.samples.processing import ResonantFilter
from waveshaper_oracle import waveshaper_audio

from enge import _native, effects, filters


def follower_graph() -> audio_effects.EffectGraph:
    return audio_effects.EffectGraph.model_validate(
        {
            "scope": "master",
            "inputs": [
                {
                    "name": "main",
                    "channels": ["left", "right"],
                    "source": {"kind": "main"},
                },
                {
                    "name": "detector",
                    "channels": ["left", "right"],
                    "source": {"kind": "host", "stream": "detector"},
                },
            ],
            "processors": [
                {"kind": "gain", "name": "gain"},
                {
                    "kind": "follower",
                    "name": "level",
                    "attack_seconds": 0.005,
                    "release_seconds": 0.01,
                },
            ],
            "connections": [
                {
                    "processor": "gain",
                    "port": "input",
                    "source": {"kind": "input", "input": "main"},
                },
                {
                    "processor": "level",
                    "port": "input",
                    "source": {"kind": "input", "input": "detector"},
                },
            ],
            "output": {"kind": "processor", "processor": "gain"},
            "maximum_block_frames": 48000,
            "bindings": [
                {"kind": "follower", "name": "amplitude", "processor": "level"}
            ],
            "modulation": {
                "sources": [
                    {"name": "amplitude", "scope": "voice", "minimum": 0, "maximum": 1}
                ],
                "parameters": [
                    {
                        "target": {"name": "gain", "parameter": "gain_db"},
                        "scope": "voice",
                        "unit": "db",
                        "default": 0,
                        "minimum": -63,
                        "maximum": 0,
                    }
                ],
                "routes": [
                    {
                        "name": "follow",
                        "source": "amplitude",
                        "target": {"name": "gain", "parameter": "gain_db"},
                        "operation": "add",
                        "unit": "db",
                        "points": [
                            {"input": 0, "amount": -60},
                            {"input": 1, "amount": 0},
                        ],
                    }
                ],
            },
        }
    )


def test_follower_linked_peak_attack_release_end_and_portable_replay(
    tmp_path: Path,
) -> None:
    prepared = effects.prepare(follower_graph(), 48000)
    level_change, input_end, split = 2400, 4800, 4728
    frames = np.arange(48000)
    source = np.column_stack(
        [0.2 * np.sin(2 * np.pi * f * frames / 48000) for f in [220, 330]]
    )
    source[input_end:] = 0
    peak = np.zeros(48000)
    peak[:level_change] = 0.8
    peak[level_change:input_end] = 0.2
    detector = np.column_stack([-peak, peak / 2])
    first = 0.8 * (1 - np.exp(-np.arange(1, level_change + 1) / 240))
    second = 0.2 + (first[-1] - 0.2) * np.exp(
        -np.arange(1, input_end - level_change + 1) / 480
    )
    release = second[-1] * np.exp(-np.arange(1, 48001 - input_end) / 480)
    level = np.concatenate([first, second, release])
    base = -3 * np.clip((frames - 4700) / 400, 0, 1)
    expected = source * (10 ** ((base - 60 + 60 * level) / 20))[:, None]
    inputs = {"main": source, "detector": detector}
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=4700,
            ordinal=0,
            processor="gain",
            parameter="gain_db",
            value=-3,
            duration_frames=400,
        ),
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main"),
        audio_effects.InputEndAction(tick=input_end, ordinal=1, input="detector"),
    ]
    for origin, target in [
        ("numpy", "native"),
        ("native", "numpy"),
        ("native", "native"),
    ]:
        renderer = effects.OfflineEffects(prepared, origin)
        before = renderer.advance(
            {n: a[:split] for n, a in inputs.items()},
            [a for a in actions if a.tick < split],
            0,
            split,
        )
        saved = effects.EffectSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        assert saved.processors["level"].follower_level == pytest.approx(
            level[split - 1]
        )
        restored = effects.OfflineEffects(prepared, target)
        restored.restore(saved)
        if target == "native":
            before_rejection = restored.snapshot()
            broken = saved.model_copy(deep=True)
            broken.processors["level"].follower_level = -1
            with pytest.raises(ValueError, match="follower level"):
                restored.restore(broken)
            assert restored.snapshot() == before_rejection
        after = restored.advance(
            {n: a[split:] for n, a in inputs.items()},
            [a for a in actions if a.tick >= split],
            split,
            48000,
        )
        assert restored.drained
        assert restored.snapshot().processors["level"].follower_level == 0
        check_audio(
            tmp_path / f"follower-{origin}-{target}.wav",
            np.vstack([before, after]),
            expected,
        )
    actual, replay, drained = callback_audio(prepared, inputs, actions, split=split)
    assert drained
    check_audio(tmp_path / "follower-callback.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


@pytest.mark.parametrize(
    "response", ["bandpass", "notch"], ids=["auto-wah", "dynamic-notch"]
)
def test_follower_tracks_sidechain_into_resonant_cutoff(
    tmp_path: Path, response: Literal["bandpass", "notch"]
) -> None:
    raw = follower_graph().model_dump(mode="json")
    wah = {
        "name": "wah",
        "response": response,
        "cutoff_hz": 400,
        "q": 2,
    }
    raw["processors"][0] = {"kind": "filter", "name": "gain", "filters": [wah]}
    parameter = raw["modulation"]["parameters"][0]
    target = {"name": "gain", "parameter": "wah-cutoff_hz"}
    parameter.update(target=target, unit="hz", default=400, minimum=400, maximum=2400)
    raw["modulation"]["routes"][0].update(
        target=target,
        unit="hz",
        points=[{"input": 0, "amount": 0}, {"input": 1, "amount": 2000}],
    )
    graph = audio_effects.EffectGraph.model_validate(raw)
    prepared = effects.prepare(graph, 48000)
    assert prepared.latency_frames == 0

    frames = np.arange(48000)
    source = np.column_stack(
        [0.2 * np.sin(2 * np.pi * f * frames / 48000) for f in (440, 1500)]
    )
    attack_start, detector_end, active_end = 2400, 4800, 9000
    peak = np.zeros(48000)
    peak[attack_start:detector_end] = 0.8
    inputs = {"main": source, "detector": np.column_stack([peak / 2, -peak])}
    attack = 0.8 * (1 - np.exp(-np.arange(1, detector_end - attack_start + 1) / 240))
    release = attack[-1] * np.exp(-np.arange(1, active_end - detector_end + 1) / 480)
    cutoff = 400 + 2000 * np.concatenate([np.zeros(attack_start), attack, release])
    bandpass = [ResonantFilter.model_validate({**wah, "response": "bandpass"})]
    values = np.column_stack([cutoff, np.full_like(cutoff, 2)])[:, None, :]
    filtered, _ = filters.filter_samples(
        bandpass,
        filters.initial_states(bandpass, 2),
        source[:active_end],
        values,
        48000,
    )
    expected = np.zeros_like(source)
    expected[:active_end] = (
        source[:active_end] - filtered if response == "notch" else filtered
    )
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=detector_end, ordinal=0, input="detector"),
        audio_effects.StopAction(tick=active_end, ordinal=0),
    ]
    split = detector_end + 117
    backend_pairs: list[
        tuple[Literal["numpy", "native"], Literal["numpy", "native"]]
    ] = [
        ("numpy", "native"),
        ("native", "numpy"),
    ]
    for origin, target_backend in backend_pairs:
        renderer = effects.OfflineEffects(prepared, origin)
        head = renderer.advance(
            {n: a[:split] for n, a in inputs.items()}, actions[:1], 0, split
        )
        resumed = effects.OfflineEffects(prepared, target_backend)
        resumed.restore(
            effects.EffectSnapshot.model_validate_json(
                renderer.snapshot().model_dump_json()
            )
        )
        blocks = [head]
        for start in range(split, active_end, 751):
            end = min(start + 751, active_end)
            blocks.append(
                resumed.advance(
                    {n: a[start:end] for n, a in inputs.items()}, [], start, end
                )
            )
        blocks.append(
            resumed.advance(
                {n: a[active_end:] for n, a in inputs.items()},
                actions[1:],
                active_end,
                48000,
            )
        )
        check_audio(
            tmp_path / f"{response}-{origin}-{target_backend}.wav",
            np.concatenate(blocks),
            expected,
        )
    actual, replay, drained = callback_audio(prepared, inputs, actions, split=split)
    assert drained
    check_audio(tmp_path / f"{response}-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)


@pytest.mark.parametrize("target_kind", ["delay", "drive"])
def test_follower_controls_fractional_delay_or_shaper_drive(
    tmp_path: Path, target_kind: str
) -> None:
    raw = follower_graph().model_dump(mode="json")
    raw["processors"][1].update(attack_seconds=0, release_seconds=0)
    if target_kind == "delay":
        raw["processors"][0] = {
            "kind": "modulated_delay",
            "name": "gain",
            "base_delay_seconds": 0.003,
            "maximum_delay_seconds": 0.006,
            "depth_seconds": 0,
            "rate_hz": 1,
            "feedback": 0,
        }
        name, unit, base, span = "base_delay_seconds", "seconds", 0.003, 0.002
    else:
        raw["processors"][0] = {"kind": "waveshaper", "name": "gain", "drive": 2}
        name, unit, base, span = "drive", "ratio", 2.0, 0.75
    target = {"name": "gain", "parameter": name}
    raw["modulation"]["parameters"][0].update(
        target=target, unit=unit, default=base, minimum=base, maximum=base + span
    )
    raw["modulation"]["routes"][0].update(
        target=target,
        unit=unit,
        points=[{"input": 0, "amount": 0}, {"input": 1, "amount": span}],
    )
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    frames = np.arange(48000)
    source = 0.25 * np.sin(2 * np.pi * frames[:, None] * np.array([750, 1200]) / 48000)
    source[3803:] = 0
    level = 0.5 + 0.5 * np.sin(2 * np.pi * 70 * frames / 48000)
    level[2401:] = 0
    control = base + span * level
    inputs = {"main": source, "detector": np.column_stack([-level, level / 2])}
    if target_kind == "delay":
        expected = np.column_stack(
            [
                np.interp(
                    frames - 48000 * control,
                    np.arange(-1, 48000),
                    np.concatenate([[0], channel]),
                )
                for channel in source.T
            ]
        )
    else:
        expected = waveshaper_audio(source, control)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=2401, ordinal=0, input="detector"),
        audio_effects.InputEndAction(tick=3803, ordinal=0, input="main"),
    ]
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance(inputs, actions, 0, 48000)
        assert renderer.drained
        check_audio(tmp_path / f"follow-{target_kind}-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(prepared, inputs, actions, split=2393)
    assert drained
    check_audio(tmp_path / f"follow-{target_kind}-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)


@pytest.mark.parametrize("delayed_path", ["detector", "audio"])
def test_follower_and_generator_contributions_align_with_delayed_audio(
    tmp_path: Path,
    delayed_path: str,
) -> None:
    raw = follower_graph().model_dump(mode="json")
    raw["processors"].append({"kind": "waveshaper", "name": "shape", "mix": 0})
    connection = raw["connections"][1 if delayed_path == "detector" else 0]
    source = connection["source"]
    connection["source"] = {"kind": "processor", "processor": "shape"}
    raw["connections"].append({"processor": "shape", "port": "input", "source": source})
    raw["processors"][1].update(attack_seconds=0, release_seconds=0)
    raw["envelfos"] = {"motion": {"kind": "lfo", "shape": "square", "rate": 20}}
    raw["bindings"].append({"kind": "envelfo", "name": "motion", "reference": "motion"})
    raw["modulation"]["sources"].append(
        {"name": "motion", "scope": "voice", "minimum": -1, "maximum": 1}
    )
    raw["modulation"]["parameters"][0].update(minimum=-66, maximum=6)
    raw["modulation"]["routes"].extend(
        [
            {
                "name": "motion-add",
                "source": "motion",
                "target": {"name": "gain", "parameter": "gain_db"},
                "operation": "add",
                "unit": "db",
                "points": [{"input": -1, "amount": -3}, {"input": 1, "amount": 3}],
            },
            {
                "name": "amplitude-multiply",
                "source": "amplitude",
                "target": {"name": "gain", "parameter": "gain_db"},
                "operation": "multiply",
                "unit": "ratio",
                "points": [{"input": 0, "amount": 0.5}, {"input": 1, "amount": 1}],
            },
        ]
    )
    graph = audio_effects.EffectGraph.model_validate(raw)
    prepared = effects.prepare(graph, 48000)
    assert prepared.order == graph.order()
    assert prepared.latencies == graph.latencies(48000)
    assert prepared.layouts == {
        "gain": ["left", "right"],
        "level": ["level"],
        "shape": ["left", "right"],
    }
    latency = prepared.latency_frames
    assert latency == 48
    # Snapshot after the square wave flips and before the delayed output uses it.
    split, active_end = 1237, 4800
    frames = np.arange(48000)
    source = np.repeat(
        (0.1 * np.sin(2 * np.pi * 440 * frames / 48000))[:, None], 2, axis=1
    )
    peak = 0.4 + 0.2 * np.sin(2 * np.pi * 70 * frames / 48000)
    detector = np.column_stack([peak / 2, -peak])
    db = (-60 + 60 * peak + np.where(frames % 2400 < 1200, 3, -3)) * (0.5 + 0.5 * peak)
    expected = np.zeros_like(source)
    dry_end = active_end - latency
    expected[latency:active_end] = (
        source[:dry_end] * (10 ** (db[:dry_end] / 20))[:, None]
    )
    inputs = {"main": source, "detector": detector}
    stop: list[audio_effects.EffectAction] = [
        audio_effects.StopAction(tick=active_end, ordinal=0)
    ]
    for origin, target in [("numpy", "native"), ("native", "numpy")]:
        renderer = effects.OfflineEffects(prepared, origin)
        before = renderer.advance(
            {n: a[:split] for n, a in inputs.items()}, [], 0, split
        )
        saved = effects.EffectSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        restored = effects.OfflineEffects(prepared, target)
        restored.restore(saved)
        if target == "native":
            before_rejection = restored.snapshot()
            broken = saved.model_copy(deep=True)
            broken.processors["gain"].route_delays["motion-add"].history.pop()
            with pytest.raises(ValueError, match="modulation delay"):
                restored.restore(broken)
            assert restored.snapshot() == before_rejection
        after = restored.advance(
            {n: a[split:] for n, a in inputs.items()}, stop, split, 48000
        )
        check_audio(
            tmp_path / f"aligned-{origin}-{target}.wav",
            np.vstack([before, after]),
            expected,
        )
    actual, replay, drained = callback_audio(prepared, inputs, stop, split=split)
    assert drained
    check_audio(tmp_path / "aligned-callback.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


def test_follower_domain_failure_zeros_callback_and_restores(tmp_path: Path) -> None:
    prepared = effects.prepare(follower_graph(), 48000)
    runtime = _native.LiveRuntime.empty(48000, 2, 48000, 64)
    runtime.set_effect_graph(
        *effects.native_live_graph(prepared), 4, input_routes=[[-2], [-2]]
    )
    saved = runtime.snapshot()
    source = np.full((48000, 2), 0.1)
    output = np.ones_like(source)
    with pytest.raises(ValueError, match="outside its domain"):
        runtime.process_into(output, [source, np.full_like(source, 2)])
    assert runtime.failed()
    check_audio(tmp_path / "failed.wav", output, np.zeros_like(source))
    runtime.restore(saved)
    runtime.process_into(output, [source, np.full_like(source, 1e-32)])
    check_audio(tmp_path / "recovered.wav", output, source * 0.001)

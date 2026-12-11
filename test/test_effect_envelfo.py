import json
from pathlib import Path

import numpy as np
import pytest
from test_effects import graph_input
from test_envelfo_latch import latch_score
from test_envelfo_slew import slew_score
from test_live import native_oscillator_runtime
from test_synth import check_audio
from ufor import audio_effects
from ufor.control import TempoMap
from ufor.samples import processing
from waveshaper_oracle import waveshaper_audio

from enge import _native, effects


def modulated_graph(kind: str) -> tuple[audio_effects.EffectGraph, str, float, float]:
    processors: dict[str, audio_effects.Processor] = {
        "gain": audio_effects.Gain(name="fx", gain_db=-6),
        "clip": audio_effects.Waveshaper(name="fx", drive=2),
        "fold": audio_effects.Waveshaper(name="fx", curve="fold", drive=2),
        "half": audio_effects.Waveshaper(name="fx", curve="half_wave", drive=2),
        "full": audio_effects.Waveshaper(name="fx", curve="full_wave", drive=2),
        "octave": audio_effects.OctaveDivider(name="fx", release_seconds=0.02),
        "limiter": audio_effects.Limiter(name="fx"),
        "transient": audio_effects.TransientShaper(
            name="fx", attack_gain_db=6, sustain_gain_db=-3
        ),
        "crush": audio_effects.Bitcrusher(name="fx", bits=8, hold_frames=17, mix=0.5),
        "crush-bits": audio_effects.Bitcrusher(name="fx", bits=8, hold_frames=17),
        "phaser": audio_effects.Phaser(name="fx", feedback=0.5),
        "highpass": audio_effects.Highpass(name="fx", cutoff_hz=1000),
        "gate": audio_effects.Gate(name="fx"),
        "expander": audio_effects.Expander(name="fx"),
        "filter": audio_effects.Filter(
            name="fx",
            filters=[
                processing.ResonantFilter(
                    name="low", response="lowpass", cutoff_hz=1000, q=0.7
                )
            ],
        ),
        "grain": audio_effects.Granulator(
            name="fx",
            duration_seconds=0.02,
            density_hz=30,
            history_seconds=0.05,
            maximum_grains=4,
        ),
        "tap": audio_effects.TapDelay(
            name="fx", delay_seconds=0.005, maximum_delay_seconds=0.01, feedback=0.25
        ),
        "damped-tap": audio_effects.TapDelay(
            name="fx",
            delay_seconds=0.005,
            maximum_delay_seconds=0.01,
            feedback=0.5,
            damping_hz=1200,
        ),
        "matrix-delay": audio_effects.MatrixDelay(
            name="fx",
            delay_seconds=0.005,
            maximum_delay_seconds=0.01,
            feedback=0.5,
            damping_hz=1200,
            feedback_matrix=[[0, 1], [1, 0]],
        ),
        "resonant": audio_effects.ResonantDelay(
            name="fx",
            frequency_hz=440,
            damping_hz=6000,
            decay_seconds=0.03,
        ),
        "chorus": audio_effects.ModulatedDelay(
            name="fx",
            base_delay_seconds=0.005,
            depth_seconds=0,
            maximum_delay_seconds=0.01,
            rate_hz=1,
            feedback=0.25,
        ),
        "multiply": audio_effects.Multiply(name="fx", mix=0.5),
    }
    parameter, default, depth, unit = {
        "gain": ("gain_db", -6, 3, "db"),
        "clip": ("drive", 2, 0.5, "ratio"),
        "fold": ("drive", 2, 0.5, "ratio"),
        "half": ("drive", 2, 0.5, "ratio"),
        "full": ("drive", 2, 0.5, "ratio"),
        "octave": ("threshold", 0.01, 0.002, "ratio"),
        "limiter": ("release_seconds", 0.05, 0.02, "seconds"),
        "transient": ("attack_gain_db", 6, 3, "db"),
        "crush": ("mix", 0.5, 0.25, "ratio"),
        "crush-bits": ("bits", 8, 2, "ratio"),
        "phaser": ("sweep", 0, 0.5, "ratio"),
        "highpass": ("cutoff_hz", 1000, 250, "hz"),
        "gate": ("hold_seconds", 0.01, 0.005, "seconds"),
        "expander": ("ratio", 2, 0.5, "ratio"),
        "filter": ("low-cutoff_hz", 1000, 250, "hz"),
        "grain": ("duration_seconds", 0.02, 0.005, "seconds"),
        "tap": ("delay_seconds", 0.005, 0.001, "seconds"),
        "damped-tap": ("damping_hz", 1200, 400, "hz"),
        "matrix-delay": ("damping_hz", 1200, 400, "hz"),
        "resonant": ("decay_seconds", 0.03, 0.01, "seconds"),
        "chorus": ("base_delay_seconds", 0.005, 0.001, "seconds"),
        "multiply": ("mix", 0.5, 0.25, "ratio"),
    }[kind]
    raw = {
        "scope": "master",
        "inputs": [graph_input().model_dump()],
        "processors": [processors[kind].model_dump()],
        "connections": [
            {"processor": "fx", "port": p, "source": {"kind": "input", "input": "main"}}
            for p in sorted(audio_effects.processor_ports(processors[kind]))
        ],
        "output": {"kind": "processor", "processor": "fx"},
        "maximum_block_frames": 48000,
        "envelfos": {"motion": {"kind": "lfo", "shape": "square", "rate": 2}},
        "bindings": [{"kind": "envelfo", "name": "motion", "reference": "motion"}],
        "modulation": {
            "sources": [
                {"name": "motion", "scope": "voice", "minimum": -1, "maximum": 1}
            ],
            "parameters": [
                {
                    "target": {"name": "fx", "parameter": parameter},
                    "unit": unit,
                    "scope": "voice",
                    "minimum": default - 2 * depth,
                    "maximum": default + 2 * depth,
                    "default": default,
                }
            ],
            "routes": [
                {
                    "name": "motion",
                    "source": "motion",
                    "target": {"name": "fx", "parameter": parameter},
                    "unit": unit,
                    "operation": "add",
                    "points": [
                        {"input": -1, "amount": -depth},
                        {"input": 1, "amount": depth},
                    ],
                }
            ],
        },
    }
    return audio_effects.EffectGraph.model_validate(raw), parameter, default, depth


def test_native_effect_controls_check_authored_processor_identity_and_defaults() -> (
    None
):
    graph, _, _, _ = modulated_graph("gain")
    targets, routes = _native.PreparedEffectGraph(
        graph.model_dump_json()
    ).control_plan()
    assert targets == [(0, 0, -12, 0)]
    assert routes == [(0, -1, 0, 0, [(-1, -3), (1, 3)], -1, 1, "motion")]
    data = graph.model_dump(mode="json")
    data["processors"][0]["name"] = "wrong"
    with pytest.raises(ValueError, match="unknown effect modulation target processor"):
        _native.PreparedEffectGraph(json.dumps(data))
    data["processors"][0]["name"] = graph.processors[0].name
    data["modulation"]["parameters"][0]["default"] = -3
    with pytest.raises(ValueError, match="default must match the processor"):
        _native.PreparedEffectGraph(json.dumps(data))


def test_effect_preparation_checks_authored_generator_references() -> None:
    graph, _, _, _ = modulated_graph("gain")
    broken = graph.model_copy(update={"envelfos": {}})
    with pytest.raises(ValueError, match="unknown local generator"):
        effects.prepare(broken, 48000)


def test_native_delay_control_bounds_combine_base_and_depth() -> None:
    graph, _, _, _ = modulated_graph("chorus")
    raw = graph.model_dump(mode="json")
    document = raw["modulation"]
    depth = {
        "target": {"name": "fx", "parameter": "depth_seconds"},
        "unit": "seconds",
        "scope": "voice",
        "minimum": 0,
        "maximum": 0.002,
        "default": 0,
    }
    document["parameters"].append(depth)
    audio_effects.EffectGraph.model_validate(raw)
    targets, _ = _native.PreparedEffectGraph(json.dumps(raw)).control_plan()
    assert targets == [(0, 0, 0.003, 0.007), (0, 3, 0, 0.002)]
    depth["maximum"] = 0.004
    with pytest.raises(
        ValueError, match="modulation domains exceed the prepared delay span"
    ):
        audio_effects.EffectGraph.model_validate(raw)
    with pytest.raises(
        ValueError, match="modulation domains exceed the prepared delay span"
    ):
        _native.PreparedEffectGraph(json.dumps(raw))


@pytest.fixture(scope="module")
def effect_motion_input() -> tuple[np.ndarray, np.ndarray]:
    onset = np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    audio = native_oscillator_runtime().process_actions(48000, 0, 1, 0, onset)
    onset.setflags(write=False)
    audio.setflags(write=False)
    return onset, audio


@pytest.mark.parametrize(
    "kind",
    [
        "gain",
        "clip",
        "fold",
        "half",
        "full",
        "octave",
        "limiter",
        "transient",
        "crush",
        "crush-bits",
        "phaser",
        "highpass",
        "gate",
        "expander",
        "filter",
        "grain",
        "tap",
        "damped-tap",
        "matrix-delay",
        "resonant",
        "chorus",
        "multiply",
    ],
)
def test_effect_envelfo_matches_automation_and_native_callback_replay(
    tmp_path: Path, kind: str, effect_motion_input: tuple[np.ndarray, np.ndarray]
) -> None:
    graph, parameter, default, depth = modulated_graph(kind)
    raw = graph.model_dump()
    half_period = 1200 if kind in {"grain", "resonant"} else 300
    raw["envelfos"]["motion"]["rate"] = 24000 // half_period
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    raw.update(envelfos={}, bindings=[], modulation={})
    static = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    start_action, source = effect_motion_input
    active_end, split = 5 * half_period, 3 * half_period - 101
    stop: list[audio_effects.EffectAction] = [
        audio_effects.StopAction(tick=active_end, ordinal=0)
    ]
    automation = [
        audio_effects.ParameterAction(
            tick=t,
            ordinal=0,
            processor="fx",
            parameter=parameter,
            value=default + depth * (-1 if i % 2 else 1),
        )
        for i, t in enumerate(range(0, active_end, half_period))
    ]
    expected = effects.OfflineEffects(static, "native").advance(
        {"main": source}, [*automation, *stop], 0, 48000
    )
    restore = kind in {"gain", "fold", "grain", "damped-tap"}
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        if restore:
            head = renderer.advance({"main": source[:split]}, [], 0, split)
            saved = effects.EffectSnapshot.model_validate_json(
                renderer.snapshot().model_dump_json()
            )
            renderer.restore(saved)
            actual = np.concatenate(
                [head, renderer.advance({"main": source[split:]}, stop, split, 48000)]
            )
        else:
            actual = renderer.advance({"main": source}, stop, 0, 48000)
        assert renderer.drained
        if backend == "numpy":
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)
        else:
            check_audio(tmp_path / "offline-envelfo.wav", actual, expected)

    runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
    runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
    effects.configure_native_generators(runtime, prepared)
    runtime.submit(0, start_action)
    actual = np.empty_like(source)
    for start in range(0, split, 997):
        runtime.process_into(actual[start : min(start + 997, split)])
    saved_native = runtime.snapshot() if restore else None
    for start in range(split, active_end, 997):
        runtime.process_into(actual[start : min(start + 997, active_end)])
    stop_rows = effects.native_live_actions(
        prepared, stop, active_end, active_end + 997
    )
    runtime.submit_effects(stop_rows)
    for start in range(active_end, 48000, 997):
        runtime.process_into(actual[start : min(start + 997, 48000)])
    assert runtime.effects_drained
    check_audio(tmp_path / "callback-envelfo.wav", actual, expected)
    if saved_native is not None:
        runtime.restore(saved_native)
        replay_end = active_end + 521
        replay = np.empty_like(actual[:replay_end])
        for start in range(split, active_end, 521):
            runtime.process_into(replay[start : min(start + 521, active_end)])
        runtime.submit_effects(stop_rows)
        runtime.process_into(replay[active_end:])
        np.testing.assert_array_equal(replay[split:], actual[split:replay_end])


@pytest.mark.parametrize("clock", ["seconds", "beats"])
def test_effect_patch_retains_slew_and_tempo_clock_across_backends(
    tmp_path: Path, clock: str, effect_motion_input: tuple[np.ndarray, np.ndarray]
) -> None:
    graph, _, _, _ = modulated_graph("clip")
    raw = graph.model_dump()
    raw["envelfos"] = {
        "motion": slew_score(
            320, 160, 0.5, clock, rate="2" if clock == "beats" else "80"
        )
        .body.voices[0]
        .envelfos["gesture"]
        .model_dump()
    }
    raw["bindings"][0]["output"] = "value"
    raw["modulation"]["sources"][0]["minimum"] = 0
    raw["modulation"]["parameters"][0]["maximum"] = 4
    raw["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": 0},
        {"input": 1, "amount": 1},
    ]
    graph = audio_effects.EffectGraph.model_validate(raw)
    tempo = (
        TempoMap.model_validate(
            {
                "points": [
                    {"at_seconds": "0", "beat": "0", "bpm": "4800"},
                    {
                        "at_seconds": "1/320",
                        "beat": "1/4",
                        "bpm": "4800",
                        "running": False,
                    },
                ]
            }
        )
        if clock == "beats"
        else None
    )
    prepared = effects.prepare(graph, 48000, tempo)
    split, active_end = 351, 1200
    inputs = (
        np.where(np.arange(active_end) >= 150, 1.0, -1.0)
        if clock == "beats"
        else np.tile(np.repeat([-1.0, 1.0], 300), 2)
    )
    smooth = np.empty(active_end)
    smooth[0] = 0.5
    for i in range(1, active_end):
        smooth[i] = (
            min(inputs[i], smooth[i - 1] + 320 / 48000)
            if inputs[i] >= smooth[i - 1]
            else max(inputs[i], smooth[i - 1] - 160 / 48000)
        )
    start_action, source = effect_motion_input
    drive = (2.5 + 0.5 * smooth)[:, None]
    expected = np.zeros_like(source)
    expected[:active_end] = waveshaper_audio(source[:active_end], drive)
    stop = audio_effects.StopAction(tick=active_end, ordinal=0)
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        head = renderer.advance({"main": source[:split]}, [], 0, split)
        saved = effects.EffectSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        renderer.restore(saved)
        tail = renderer.advance(
            {"main": source[split:active_end]}, [], split, active_end
        )
        silence = renderer.advance(
            {"main": source[active_end:]}, [stop], active_end, 48000
        )
        actual = np.concatenate([head, tail, silence])
        check_audio(tmp_path / f"slew-{backend}.wav", actual, expected)
    runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
    runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
    effects.configure_native_generators(runtime, prepared)
    runtime.submit(0, start_action)
    actual = np.empty_like(source)
    for start in range(0, split, 997):
        runtime.process_into(actual[start : min(start + 997, split)])
    saved_native = runtime.snapshot()
    for start in range(split, active_end, 997):
        runtime.process_into(actual[start : min(start + 997, active_end)])
    runtime.submit_effects(
        effects.native_live_actions(prepared, [stop], active_end, 48000)
    )
    for start in range(active_end, 48000, 997):
        runtime.process_into(actual[start : min(start + 997, 48000)])
    runtime.restore(saved_native)
    replay = np.empty_like(actual[:active_end])
    for start in range(split, active_end, 521):
        runtime.process_into(replay[start : min(start + 521, active_end)])
    check_audio(tmp_path / "slew-callback.wav", actual, expected)
    np.testing.assert_array_equal(replay[split:], actual[split:active_end])


def test_effect_routes_compose_over_an_automated_base_value(tmp_path: Path) -> None:
    graph, _, _, _ = modulated_graph("gain")
    raw = graph.model_dump()
    raw["envelfos"]["motion"]["rate"] = "8"
    raw["modulation"]["parameters"][0].update(minimum=-24, maximum=6)
    raw["modulation"]["routes"].append(
        {
            "name": "scale",
            "source": "motion",
            "target": {"name": "fx", "parameter": "gain_db"},
            "unit": "ratio",
            "operation": "multiply",
            "points": [{"input": -1, "amount": 0.5}, {"input": 1, "amount": 1}],
        }
    )
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    start_action = np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    source = native_oscillator_runtime().process_actions(48000, 0, 1, 0, start_action)
    active_end = 12000
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=2501,
            ordinal=0,
            processor="fx",
            parameter="gain_db",
            value=-9,
            duration_frames=1500,
        ),
        audio_effects.StopAction(tick=active_end, ordinal=0),
    ]
    frames = np.arange(active_end)
    base = -6 - 3 * np.clip((frames - 2501) / 1500, 0, 1)
    positive = (frames // 3000) % 2 == 0
    gain = (base + np.where(positive, 3, -3)) * np.where(positive, 1, 0.5)
    expected = np.zeros_like(source)
    expected[:active_end] = source[:active_end] * 10 ** (gain[:, None] / 20)
    actual = effects.OfflineEffects(prepared).advance(
        {"main": source}, actions, 0, 48000
    )
    check_audio(tmp_path / "automated-base.wav", actual, expected)
    runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
    runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
    effects.configure_native_generators(runtime, prepared)
    runtime.submit(0, start_action)
    actual = np.empty_like(source)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        batch = [a for a in actions if start <= a.tick < end]
        if batch:
            runtime.submit_effects(
                effects.native_live_actions(prepared, batch, start, end)
            )
        runtime.process_into(actual[start:end])
    check_audio(tmp_path / "automated-base-callback.wav", actual, expected)


@pytest.mark.parametrize("end_tick", [0, 2400])
def test_effect_envelope_releases_over_a_delay_tail_and_restores(
    tmp_path: Path,
    end_tick: int,
) -> None:
    graph, _, _, _ = modulated_graph("gain")
    raw = graph.model_dump()
    raw["processors"].insert(
        0,
        audio_effects.TapDelay(
            name="echo", delay_seconds=0.005, maximum_delay_seconds=0.005, feedback=0.8
        ).model_dump(),
    )
    raw["connections"] = [
        {
            "processor": "echo",
            "port": "input",
            "source": {"kind": "input", "input": "main"},
        },
        {
            "processor": "fx",
            "port": "input",
            "source": {"kind": "processor", "processor": "echo"},
        },
    ]
    raw["envelfos"] = {
        "motion": {
            "kind": "envelope",
            "initial": 0,
            "segments": [
                {"duration": "2401/96000 s", "to": 1, "curve": 4},
                {"duration": None},
            ],
            "release": [{"duration": "2401/96000 s", "to": 0, "curve": -4}],
        }
    }
    raw["modulation"]["sources"][0]["minimum"] = 0
    raw["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": -6},
        {"input": 1, "amount": 6},
    ]
    raw["modulation"]["parameters"][0].update(minimum=-24, maximum=0)
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    raw.update(envelfos={}, bindings=[], modulation={})
    raw["processors"][1]["gain_db"] = 0
    static = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    source = np.column_stack([np.sin(2 * np.pi * np.arange(48000) / 97)] * 2)
    input_end = audio_effects.InputEndAction(tick=end_tick, ordinal=2, input="main")
    stop = audio_effects.StopAction(tick=6000, ordinal=0)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=end_tick, ordinal=0, processor="fx", parameter="gain_db", value=-8
        ),
        audio_effects.ParameterAction(
            tick=end_tick,
            ordinal=1,
            processor="fx",
            parameter="gain_db",
            value=-14,
            duration_frames=600,
        ),
        input_end,
        stop,
    ]
    expected = effects.OfflineEffects(static).advance(
        {"main": source}, [input_end, stop], 0, 48000
    )
    frames = np.arange(48000)
    attack_progress = np.clip(frames / 1200.5, 0, 1)
    release_progress = np.clip((frames - end_tick) / 1200.5, 0, 1)
    env = np.where(
        frames < end_tick,
        np.expm1(4 * attack_progress) / np.expm1(4),
        1 - np.expm1(-4 * release_progress) / np.expm1(-4) if end_tick else 0,
    )
    base = np.where(
        frames < end_tick, -6, -8 - np.minimum(frames - end_tick, 600) / 100
    )
    expected *= 10 ** ((base[:, None] - 6 + 12 * env[:, None]) / 20)
    split = 2701
    if end_tick:
        assert np.any(expected[split:3600])
    for origin in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, origin)
        head = renderer.advance({"main": source[:split]}, actions[:-1], 0, split)
        saved = effects.EffectSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        for target in ("numpy", "native"):
            resumed = effects.OfflineEffects(prepared, target)
            resumed.restore(saved)
            blocks = [head]
            for start in range(split, 48000, 521):
                end = min(start + 521, 48000)
                batch = [a for a in actions if start <= a.tick < end]
                blocks.append(
                    resumed.advance({"main": source[start:end]}, batch, start, end)
                )
            check_audio(
                tmp_path / f"release-{origin}-{target}.wav",
                np.concatenate(blocks),
                expected,
            )

    runtime = _native.LiveRuntime.empty(48000, 2, 997, 128)
    runtime.set_effect_graph(
        *effects.native_live_graph(prepared), 4, input_routes=[[-2]]
    )
    effects.configure_native_generators(runtime, prepared)
    actual = np.empty_like(source)
    for first, last in ((0, split), (split, 48000)):
        if first:
            live_checkpoint = runtime.snapshot()
        for start in range(first, last, 997):
            end = min(start + 997, last)
            batch = [a for a in actions if start <= a.tick < end]
            if batch:
                runtime.submit_effects(
                    effects.native_live_actions(prepared, batch, start, end)
                )
            runtime.process_into(actual[start:end], [source[start:end]])
    runtime.restore(live_checkpoint)
    replay = actual.copy()
    for start in range(split, 48000, 521):
        end = min(start + 521, 48000)
        if start <= stop.tick < end:
            runtime.submit_effects(
                effects.native_live_actions(prepared, [stop], start, end)
            )
        runtime.process_into(replay[start:end], [source[start:end]])
    check_audio(tmp_path / "release-live.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


def test_modulated_callback_failure_is_silent_and_retained(tmp_path: Path) -> None:
    graph, _, _, _ = modulated_graph("gain")
    prepared = effects.prepare(graph, 48000)
    runtime = _native.LiveRuntime([native_oscillator_runtime()], 48000, 64, 4)
    runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
    effects.configure_native_generators(runtime, prepared)
    runtime.submit(0, np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64))
    action = audio_effects.ParameterAction(
        tick=0, ordinal=0, processor="fx", parameter="gain_db", value=0
    )
    runtime.submit_effects(effects.native_live_actions(prepared, [action], 0, 48000))
    actual = np.ones((48000, 2))
    with pytest.raises(ValueError, match="outside its domain"):
        runtime.process_into(actual)
    assert runtime.failed()
    check_audio(tmp_path / "failed-callback.wav", actual, np.zeros_like(actual))


def test_effect_snapshot_preserves_pending_patch_delivery(tmp_path: Path) -> None:
    graph, _, _, _ = modulated_graph("gain")
    raw = graph.model_dump()
    patch = (
        latch_score("threshold", 1, rate_scale=10).body.voices[0].envelfos["gesture"]
    )
    raw["envelfos"]["motion"] = patch.model_dump()
    raw["bindings"][0]["output"] = "level"
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    source = np.full((48000, 2), 0.2)
    split, active_end = 1000, 4800
    expected = np.zeros_like(source)
    expected[:active_end] = effects.OfflineEffects(prepared).advance(
        {"main": source[:active_end]}, [], 0, active_end
    )
    # The threshold rises at frame 900, so the left capture is queued at the split.
    assert expected[1201, 0] != expected[1202, 0]
    stop = audio_effects.StopAction(tick=active_end, ordinal=0)
    for origin, target in (("numpy", "native"), ("native", "numpy")):
        first = effects.OfflineEffects(prepared, origin)
        head = first.advance({"main": source[:split]}, [], 0, split)
        saved = effects.EffectSnapshot.model_validate_json(
            first.snapshot().model_dump_json()
        )
        restored = effects.OfflineEffects(prepared, target)
        restored.restore(saved)
        middle = restored.advance({"main": source[split:1703]}, [], split, 1703)
        tail = restored.advance({"main": source[1703:active_end]}, [], 1703, active_end)
        silence = restored.advance(
            {"main": source[active_end:]}, [stop], active_end, 48000
        )
        check_audio(
            tmp_path / f"pending-patch-{origin}-{target}.wav",
            np.concatenate((head, middle, tail, silence)),
            expected,
        )


@pytest.mark.parametrize("minimum,maximum", [(1, 1500), (500, 30000)])
def test_native_filter_modulation_uses_authored_clamping_limits(
    tmp_path: Path, minimum: int, maximum: int
) -> None:
    graph, _, _, _ = modulated_graph("filter")
    raw = graph.model_dump()
    raw["envelfos"]["motion"]["rate"] = "16"
    raw["processors"][0]["filters"][0].update(
        boundary="clamp", minimum_hz=20, nyquist_ratio=0.9
    )
    raw["modulation"]["parameters"][0].update(minimum=minimum, maximum=maximum)
    raw["modulation"]["routes"][0]["points"] = [
        {"input": -1, "amount": minimum - 1000},
        {"input": 1, "amount": maximum - 1000},
    ]
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
    runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
    effects.configure_native_generators(runtime, prepared)
    onset = np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    source = native_oscillator_runtime().process_actions(48000, 0, 1, 0, onset)
    stop = audio_effects.StopAction(tick=6000, ordinal=0)
    expected = effects.OfflineEffects(prepared).advance(
        {"main": source}, [stop], 0, 48000
    )
    runtime.submit(0, onset)
    actual = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        if start <= stop.tick < end:
            runtime.submit_effects(
                effects.native_live_actions(prepared, [stop], start, end)
            )
        runtime.process_into(actual[start:end])
    check_audio(tmp_path / "clamped-filter.wav", actual, expected)

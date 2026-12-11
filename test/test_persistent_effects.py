from pathlib import Path

import numpy as np
import pytest
from test_compressor import compressor_graph
from test_effect_envelfo import modulated_graph
from test_effects import graph_input
from test_synth import check_audio
from ufor import audio_effects

from enge import _native, effects


def graph_audio(graph: audio_effects.EffectGraph) -> dict[str, np.ndarray]:
    time = np.arange(48000) / 48000
    return {
        i.name: np.column_stack(
            [
                0.5 + 0.5 * np.sin(2 * np.pi * (7 + c) * time)
                if isinstance(i.source, audio_effects.HostStream)
                else 0.2 * np.sin(2 * np.pi * (220 + 110 * c) * time)
                for c in range(len(i.channels))
            ]
        )
        for i in graph.inputs
    }


def callback_audio(
    prepared: effects.PreparedEffects,
    inputs: dict[str, np.ndarray],
    actions: list[audio_effects.EffectAction],
    *,
    split: int = 23928,
) -> tuple[np.ndarray, np.ndarray, bool]:
    graph = prepared.definition
    channels = len(
        next(
            i.channels
            for i in graph.inputs
            if isinstance(i.source, audio_effects.MainStream)
        )
    )
    runtime = _native.LiveRuntime.empty(48000, channels, 997, 128)
    runtime.set_effect_graph(
        *effects.native_live_graph(prepared),
        4,
        input_routes=[[-2] for _ in graph.inputs],
    )
    effects.configure_native_generators(runtime, prepared)
    frames = next(iter(inputs.values())).shape[0]
    actual = np.empty((frames, len(prepared.channels)))
    for first, end in ((0, split), (split, frames)):
        if first:
            saved = runtime.snapshot()
        for start in range(first, end, 997):
            stop = min(start + 997, end)
            batch = [a for a in actions if start <= a.tick < stop]
            if batch:
                runtime.submit_effects(
                    effects.native_live_actions(prepared, batch, start, stop)
                )
            runtime.process_into(
                actual[start:stop], [inputs[i.name][start:stop] for i in graph.inputs]
            )
    drained = runtime.effects_drained
    runtime.restore(saved)
    replay = actual.copy()
    for start in range(split, frames, 997):
        stop = min(start + 997, frames)
        batch = [a for a in actions if start <= a.tick < stop]
        if batch:
            runtime.submit_effects(
                effects.native_live_actions(prepared, batch, start, stop)
            )
        runtime.process_into(
            replay[start:stop], [inputs[i.name][start:stop] for i in graph.inputs]
        )
    assert runtime.effects_drained == drained
    return actual, replay, drained


def test_particle_delay_reads_the_jittered_delay_history(tmp_path: Path) -> None:
    window, interval, lookback, jitter = 96, 256, 240, 24
    ratio = 1.5
    rate = 48000
    prepared = effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.master,
            graph_input(),
            [
                audio_effects.Granulator(
                    name="particles",
                    duration_seconds=window / rate,
                    maximum_duration_seconds=window / rate,
                    density_hz=rate / interval,
                    lookback_seconds=lookback / rate,
                    position_jitter_seconds=jitter / rate,
                    playback_ratio=ratio,
                    history_seconds=0.01,
                    maximum_grains=1,
                )
            ],
            rate,
        ),
        rate,
    )
    source = 0.2 * np.sin(
        2 * np.pi * np.arange(rate)[:, None] * np.array([750, 1200]) / rate
    )
    end = 32013
    source[end:] = 0
    window_indices = np.arange(window)
    envelope = (0.5 - 0.5 * np.cos(2 * np.pi * window_indices / window))[:, None]
    expected = np.zeros_like(source)
    for counter, launch in enumerate(range(interval - 1, end, interval)):
        anchor = launch - lookback + jitter * audio_effects.grain_jitter(counter)
        positions = anchor - (window - 1 - window_indices) * ratio
        if positions[0] < 0:
            continue
        particle = np.column_stack(
            [np.interp(positions, np.arange(rate), channel) for channel in source.T]
        )
        expected[launch : launch + window] += particle * envelope
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main")
    ]
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance({"main": source}, actions, 0, rate)
        assert renderer.drained
        check_audio(tmp_path / f"particle-delay-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(prepared, {"main": source}, actions)
    assert drained
    check_audio(tmp_path / "particle-delay-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)


@pytest.mark.parametrize(
    "kind",
    [
        "gain",
        # All waveshaper curves use the same FIR drain and generator release.
        "clip",
        "octave",
        "limiter",
        "transient",
        "crush",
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
def test_native_input_end_releases_generators_and_drains_the_graph(
    tmp_path: Path, kind: str
) -> None:
    graph, _, _, depth = modulated_graph(kind)
    raw = graph.model_dump(mode="json")
    if kind == "grain":
        raw["processors"][0].update(lookback_seconds=0.005, density_hz=90)
    if kind == "octave":
        raw["processors"][0]["release_seconds"] = 0.0015
    if kind in ("damped-tap", "matrix-delay"):
        raw["processors"][0]["delay_seconds"] = 0.001
    raw["envelfos"]["motion"] = {
        "kind": "envelope",
        "initial": 0,
        "segments": [{"duration": "1/100 s", "to": 1}, {"duration": None}],
        "release": [{"duration": "1/100 s", "to": 0}],
    }
    raw["modulation"]["sources"][0]["minimum"] = 0
    raw["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": -depth},
        {"input": 1, "amount": depth},
    ]
    graph = audio_effects.EffectGraph.model_validate(raw)
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    input_end = 2403 if kind == "grain" else 603
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main")
    ]
    reference = effects.OfflineEffects(prepared)
    expected = reference.advance(inputs, actions, 0, 48000)
    assert np.max(np.abs(expected[:input_end])) > 0.01
    if kind in ("octave", "grain", "damped-tap", "matrix-delay"):
        assert np.max(np.abs(expected[input_end:])) > 1e-5
    assert reference.drained
    native = effects.OfflineEffects(prepared, "native")
    offline = native.advance(inputs, actions, 0, 48000)
    assert native.drained
    actual, replay, drained = callback_audio(
        prepared, inputs, actions, split=input_end + 1
    )
    assert drained
    check_audio(tmp_path / "offline-end.wav", offline, expected)
    check_audio(tmp_path / "callback-end.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


def test_native_stop_ends_a_frozen_tail_and_keeps_later_blocks_silent(
    tmp_path: Path,
) -> None:
    graph, _, _, _ = modulated_graph("grain")
    raw = graph.model_dump(mode="json")
    raw["processors"][0].update(lookback_seconds=0.005, density_hz=90)
    graph = audio_effects.EffectGraph.model_validate(raw)
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    split, stop_at = 5003, 7201
    actions: list[audio_effects.EffectAction] = [
        audio_effects.FreezeAction(tick=2401, ordinal=0, processor="fx", frozen=True),
        audio_effects.InputEndAction(tick=3603, ordinal=0, input="main"),
        audio_effects.StopAction(tick=stop_at, ordinal=0),
        audio_effects.ParameterAction(
            tick=8401, ordinal=0, processor="fx", parameter="mix", value=0.25
        ),
    ]
    reference = effects.OfflineEffects(prepared)
    expected = reference.advance(inputs, actions, 0, 48000)
    saved = reference.snapshot()
    assert saved.frame == 48000
    assert saved.stopped_at == stop_at
    assert saved.processors["fx"].parameters["mix"].target == 0.25
    assert np.max(np.abs(expected[split:stop_at])) > 0.01
    assert not np.any(expected[stop_at:])
    actual, replay, drained = callback_audio(prepared, inputs, actions, split=split)
    assert drained
    check_audio(tmp_path / "frozen-stop.wav", actual, expected)
    check_audio(tmp_path / "frozen-replay.wav", replay, actual)


@pytest.mark.parametrize(
    "kind",
    [
        "filter",
        "grain",
        "tap",
        "chorus",
        "compressor",
        "phaser",
        "highpass",
        "gate",
        "expander",
        "damped-tap",
        "matrix-delay",
        "resonant",
    ],
)
def test_effect_json_snapshots_preserve_dsp_across_backends(
    tmp_path: Path,
    kind: str,
) -> None:
    graph = (
        compressor_graph(attack=0.01, release=0.1)
        if kind == "compressor"
        else modulated_graph(kind)[0]
    )
    raw = graph.model_dump(mode="json")
    raw["maximum_block_frames"] = 48000
    split, stop, speed = 593, 1800, 2
    if kind == "grain":
        split, stop, speed = 2393, 6000, 1
        raw["processors"][0].update(
            density_hz=150,
            lookback_seconds=0.005,
            history_seconds=0.02,
            playback_ratio=0.25,
            maximum_duration_seconds=0.08,
        )
        raw["modulation"]["parameters"][0]["maximum"] = 0.08
    elif "motion" in raw.get("envelfos", {}):
        raw["envelfos"]["motion"]["rate"] = "80"
    graph = audio_effects.EffectGraph.model_validate(raw)
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    name = graph.processors[0].name
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=split - 690 // speed,
            ordinal=0,
            processor=name,
            parameter="mix",
            value=0.35,
            duration_frames=1200 // speed,
        ),
        audio_effects.ParameterAction(
            tick=split + 714 // speed,
            ordinal=0,
            processor=name,
            parameter="mix",
            value=0.8,
            duration_frames=230 // speed,
        ),
        audio_effects.StopAction(tick=stop, ordinal=0),
    ]
    if kind == "grain":
        actions.extend(
            [
                audio_effects.ParameterAction(
                    tick=1500,
                    ordinal=0,
                    processor=name,
                    parameter="duration_seconds",
                    value=0.06,
                ),
                audio_effects.FreezeAction(
                    tick=1800, ordinal=0, processor=name, frozen=True
                ),
                audio_effects.FreezeAction(
                    tick=2703, ordinal=0, processor=name, frozen=False
                ),
            ]
        )
    actions.sort(key=lambda a: (a.tick, a.ordinal))
    expected = effects.OfflineEffects(prepared, "native").advance(
        inputs, actions, 0, 48000
    )
    before = [a for a in actions if a.tick < split]
    after = [a for a in actions if a.tick >= split]
    for origin in ("numpy", "native"):
        first = effects.OfflineEffects(prepared, origin)
        head = first.advance(
            {n: a[:split] for n, a in inputs.items()}, before, 0, split
        )
        saved = effects.EffectSnapshot.model_validate_json(
            first.snapshot().model_dump_json()
        )
        targets = ("native",) if origin == "numpy" else ("numpy", "native")
        for target in targets:
            restored = effects.OfflineEffects(prepared, target)
            restored.restore(saved)
            tail = restored.advance(
                {n: a[split:] for n, a in inputs.items()}, after, split, 48000
            )
            actual = np.concatenate((head, tail))
            if origin == target:
                np.testing.assert_array_equal(actual, expected)
            else:
                check_audio(
                    tmp_path / f"portable-{origin}-{target}.wav", actual, expected
                )


def test_native_snapshot_rejection_preserves_the_running_graph(tmp_path: Path) -> None:
    graph = modulated_graph("tap")[0]
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    expected = effects.OfflineEffects(prepared, "native").advance(inputs, [], 0, 48000)
    renderer = effects.OfflineEffects(prepared, "native")
    head = renderer.advance({"main": inputs["main"][:23928]}, [], 0, 23928)
    saved = renderer.snapshot()
    bad = saved.model_copy(deep=True)
    delay = bad.processors["fx"].tap_delay
    assert delay is not None
    delay.history = []
    with pytest.raises(ValueError, match="snapshot matrix"):
        renderer.restore(bad)
    assert renderer.frame == 23928
    assert renderer.snapshot() == saved
    tail = renderer.advance({"main": inputs["main"][23928:]}, [], 23928, 48000)
    actual = np.concatenate((head, tail))
    check_audio(tmp_path / "rejected-state.wav", actual, expected)
    np.testing.assert_array_equal(actual, expected)


def test_mono_detector_delay_drains_independently_of_the_stereo_signal(
    tmp_path: Path,
) -> None:
    graph = audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        inputs=[
            graph_input(),
            audio_effects.GraphInput(
                name="side",
                channels=["mono"],
                source=audio_effects.HostStream(stream="external"),
            ),
        ],
        processors=[
            audio_effects.ModulatedDelay(
                name="movement",
                base_delay_seconds=4 / 48000,
                depth_seconds=1 / 48000,
                maximum_delay_seconds=6 / 48000,
                rate_hz=2,
                channel_phase_offsets=[0.25],
                feedback=0.6,
            ),
            audio_effects.Compressor(
                name="duck",
                threshold_db=-12,
                attack_seconds=0.005,
                release_seconds=0.02,
            ),
        ],
        connections=[
            audio_effects.Connection(
                processor="movement",
                port="input",
                source=audio_effects.InputSource(input="side"),
            ),
            audio_effects.Connection(
                processor="duck",
                port="input",
                source=audio_effects.InputSource(input="main"),
            ),
            audio_effects.Connection(
                processor="duck",
                port="detector",
                source=audio_effects.ProcessorSource(processor="movement"),
            ),
        ],
        output=audio_effects.ProcessorSource(processor="duck"),
        maximum_block_frames=48000,
    )
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    side_end, main_end = 1803, 7203
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=side_end, ordinal=0, input="side"),
        audio_effects.InputEndAction(tick=main_end, ordinal=0, input="main"),
    ]
    expected = effects.OfflineEffects(prepared).advance(inputs, actions, 0, 48000)
    assert np.any(expected[side_end + 300 : main_end])
    assert not np.any(expected[main_end:])
    actual, replay, drained = callback_audio(
        prepared, inputs, actions, split=side_end + 3
    )
    assert drained
    native = effects.OfflineEffects(prepared, "native").advance(
        inputs, actions, 0, 48000
    )
    check_audio(tmp_path / "mono-detector.wav", actual, expected)
    check_audio(tmp_path / "offline-detector.wav", native, expected)
    np.testing.assert_array_equal(replay, actual)


@pytest.mark.parametrize("duration_frames", [2.5, 4.5])
def test_granular_duration_rounds_half_frames_to_even(
    tmp_path: Path, duration_frames: float
) -> None:
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.Granulator(
                name="cloud",
                duration_seconds=duration_frames / 48000,
                density_hz=8000,
                lookback_seconds=3 / 48000,
                history_seconds=16 / 48000,
                maximum_grains=2,
            )
        ],
        48000,
    )
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    expected = effects.OfflineEffects(prepared).advance(inputs, [], 0, 48000)
    assert np.max(np.abs(expected)) > 0.01
    native = effects.OfflineEffects(prepared, "native").advance(inputs, [], 0, 48000)
    actual, replay, drained = callback_audio(prepared, inputs, [])
    assert not drained
    check_audio(tmp_path / "rounded-offline.wav", native, expected)
    check_audio(tmp_path / "rounded-callback.wav", actual, expected)
    check_audio(tmp_path / "rounded-replay.wav", replay, actual)


def test_repeated_native_input_end_silences_failure_and_restores(
    tmp_path: Path,
) -> None:
    graph = modulated_graph("tap")[0]
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    runtime = _native.LiveRuntime.empty(48000, 2, 48000, 64)
    runtime.set_effect_graph(
        *effects.native_live_graph(prepared), 2, input_routes=[[-2]]
    )
    effects.configure_native_generators(runtime, prepared)
    saved = runtime.snapshot()
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=12003, ordinal=0, input="main"),
        audio_effects.InputEndAction(tick=24003, ordinal=0, input="main"),
    ]
    runtime.submit_effects(effects.native_live_actions(prepared, actions, 0, 48000))
    actual = np.ones((48000, 2))
    with pytest.raises(ValueError, match="repeated"):
        runtime.process_into(actual, [inputs["main"]])
    assert runtime.failed()
    check_audio(tmp_path / "repeated-end-failure.wav", actual, np.zeros_like(actual))
    runtime.restore(saved)
    assert not runtime.failed()
    assert not runtime.effects_drained
    runtime.submit_effects(effects.native_live_actions(prepared, actions[:1], 0, 48000))
    runtime.process_into(actual, [inputs["main"]])
    assert runtime.effects_drained
    expected = effects.OfflineEffects(prepared).advance(inputs, actions[:1], 0, 48000)
    check_audio(tmp_path / "repeated-end-recovery.wav", actual, expected)


@pytest.mark.parametrize("automated", [False, True])
def test_slow_grains_can_outlast_the_retained_source_history(
    tmp_path: Path, automated: bool
) -> None:
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.Granulator(
                name="cloud",
                duration_seconds=0.01 if automated else 0.04,
                maximum_duration_seconds=0.04,
                density_hz=50,
                lookback_seconds=0.005,
                playback_ratio=0.25,
                history_seconds=0.02,
                maximum_grains=4,
            )
        ],
        48000,
    )
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    actions: list[audio_effects.EffectAction] = (
        [
            audio_effects.ParameterAction(
                tick=12003,
                ordinal=0,
                processor="cloud",
                parameter="duration_seconds",
                value=0.04,
                duration_frames=1300,
            )
        ]
        if automated
        else []
    )
    expected = effects.OfflineEffects(prepared).advance(inputs, actions, 0, 48000)
    assert np.max(np.abs(expected)) > 0.01
    native = effects.OfflineEffects(prepared, "native").advance(
        inputs, actions, 0, 48000
    )
    actual, replay, _ = callback_audio(prepared, inputs, actions)
    check_audio(tmp_path / "slow-offline.wav", native, expected)
    check_audio(tmp_path / "slow-callback.wav", actual, expected)
    check_audio(tmp_path / "slow-replay.wav", replay, actual)


def test_over_capacity_native_grain_failure_preserves_snapshot_recovery(
    tmp_path: Path,
) -> None:
    raw = modulated_graph("grain")[0].model_dump()
    raw.update(envelfos={}, bindings=[], modulation={})
    graph = audio_effects.EffectGraph.model_validate(raw)
    prepared = effects.prepare(graph, 48000)
    inputs = graph_audio(graph)
    runtime = _native.LiveRuntime.empty(48000, 2, 48000, 64)
    runtime.set_effect_graph(
        *effects.native_live_graph(prepared), 2, input_routes=[[-2]]
    )
    saved = runtime.snapshot()
    action = audio_effects.ParameterAction(
        tick=12003,
        ordinal=0,
        processor="fx",
        parameter="duration_seconds",
        value=0.04,
    )
    encoded = effects.native_live_actions(prepared, [action], 0, 48000)
    encoded[0, 4] = 0.06
    runtime.submit_effects(encoded)
    actual = np.ones((48000, 2))
    with pytest.raises(ValueError, match="granulator parameter"):
        runtime.process_into(actual, [inputs["main"]])
    assert runtime.failed()
    check_audio(tmp_path / "grain-cap-failure.wav", actual, np.zeros_like(actual))
    runtime.restore(saved)
    assert not runtime.failed()
    runtime.submit_effects(effects.native_live_actions(prepared, [action], 0, 48000))
    runtime.process_into(actual, [inputs["main"]])
    expected = effects.OfflineEffects(prepared).advance(inputs, [action], 0, 48000)
    check_audio(tmp_path / "grain-cap-recovery.wav", actual, expected)

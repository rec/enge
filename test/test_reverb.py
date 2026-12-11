from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from test_persistent_effects import callback_audio, graph_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import _native, effects


def reverb_graph(
    channels: int = 2, mix: float = 1.0, predelay: float = 0.0
) -> audio_effects.EffectGraph:
    return effects.serial_graph(
        audio_effects.AttachmentScope.master,
        audio_effects.GraphInput(
            name="main",
            channels=["mono"] if channels == 1 else ["left", "right"],
            source=audio_effects.MainStream(),
        ),
        [
            audio_effects.Reverb(
                name="room",
                predelay_seconds=predelay,
                maximum_predelay_seconds=0.003,
                decay_seconds=0.08,
                damping_hz=6000,
                mix=mix,
                retime_fade_frames=8,
                tail_threshold=1e-9,
            )
        ],
        48000,
    )


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("predelay_frames", [0.0, 0.5])
def test_reverb_impulse_obeys_injection_and_output_matrices(
    tmp_path: Path,
    channels: int,
    predelay_frames: float,
) -> None:
    prepared = effects.prepare(
        reverb_graph(channels, predelay=predelay_frames / 48000), 48000
    )
    source = np.zeros((48000, channels))
    source[0, 0] = 1
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=1, ordinal=0, input="main")
    ]
    reference = effects.OfflineEffects(prepared)
    expected = reference.advance({"main": source}, actions, 0, 48000)
    first = audio_effects.reverb_delay_frames(48000)[0]
    assert not np.any(expected[:first])
    amplitude = 1 / (4 * sqrt(2)) if channels == 1 else 1 / 8
    np.testing.assert_allclose(
        expected[first], amplitude * (1 - predelay_frames), rtol=1e-14
    )
    np.testing.assert_allclose(
        expected[first + 1], amplitude * predelay_frames, rtol=1e-14
    )
    assert reference.drained
    native = effects.OfflineEffects(prepared, "native")
    actual = native.advance({"main": source}, actions, 0, 48000)
    assert native.drained
    callback, replay, drained = callback_audio(prepared, {"main": source}, actions)
    assert drained
    check_audio(tmp_path / "network-offline.wav", actual, expected)
    check_audio(tmp_path / "network-callback.wav", callback, expected)
    check_audio(tmp_path / "network-replay.wav", replay, callback)


@pytest.mark.parametrize("wet_processor", ["reverb", "delay"])
def test_sidechain_ducks_only_the_wet_send(tmp_path: Path, wet_processor: str) -> None:
    wet = reverb_graph()
    if wet_processor == "delay":
        wet = effects.serial_graph(
            audio_effects.AttachmentScope.master,
            wet.inputs[0],
            [
                audio_effects.TapDelay(
                    name="room",
                    delay_seconds=0.01,
                    maximum_delay_seconds=0.01,
                    feedback=0.4,
                    mix=1,
                )
            ],
            48000,
        )
    main = audio_effects.InputSource(input="main")
    detector = audio_effects.InputSource(input="detector")
    graph = audio_effects.EffectGraph(
        scope="master",
        inputs=[
            *wet.inputs,
            audio_effects.GraphInput(
                name="detector",
                channels=["mono"],
                source=audio_effects.HostStream(stream="detector"),
            ),
        ],
        processors=[
            *wet.processors,
            audio_effects.Compressor(
                name="duck",
                threshold_db=-20,
                ratio=2,
                knee_db=0,
                attack_seconds=0.005,
                release_seconds=0.01,
            ),
            audio_effects.Mixer(
                name="sum",
                inputs=[audio_effects.MixerInput(name=n) for n in ("dry", "wet")],
            ),
        ],
        connections=[
            *wet.connections,
            audio_effects.Connection(processor="duck", port="input", source=wet.output),
            audio_effects.Connection(
                processor="duck", port="detector", source=detector
            ),
            audio_effects.Connection(processor="sum", port="dry", source=main),
            audio_effects.Connection(
                processor="sum",
                port="wet",
                source=audio_effects.ProcessorSource(processor="duck"),
            ),
        ],
        output=audio_effects.ProcessorSource(processor="sum"),
        maximum_block_frames=48000,
    )
    prepared = effects.prepare(graph, 48000)
    key_start, key_end, main_end, stop_at = 2400, 4800, 6200, 10003
    frames = np.arange(48000)
    source = np.column_stack(
        [0.2 * np.sin(2 * np.pi * f * frames / 48000) for f in (220, 333)]
    )
    source[main_end:] = 0
    key = np.zeros((48000, 1))
    key[key_start:key_end] = 1
    source_end = audio_effects.InputEndAction(tick=main_end, ordinal=0, input="main")
    stop = audio_effects.StopAction(tick=stop_at, ordinal=0)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=key_end, ordinal=0, input="detector"),
        source_end,
        stop,
    ]
    wet_only = effects.OfflineEffects(effects.prepare(wet, 48000)).advance(
        {"main": source}, [source_end, stop], 0, 48000
    )
    assert np.any(wet_only[key_start:key_end])
    assert np.any(wet_only[main_end:stop_at])
    attack = -10 * (1 - np.exp(-np.arange(1, key_end - key_start + 1) / 240))
    release = attack[-1] * np.exp(-np.arange(1, stop_at - key_end + 1) / 480)
    reduction = np.concatenate([np.zeros(key_start), attack, release])
    expected = source.copy()
    expected[:stop_at] += wet_only[:stop_at] * 10 ** (reduction[:, None] / 20)
    inputs = {"main": source, "detector": key}
    for backend in ("numpy", "native"):
        actual = effects.OfflineEffects(prepared, backend).advance(
            inputs, actions, 0, 48000
        )
        check_audio(tmp_path / f"wet-send-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(
        prepared, inputs, actions, split=key_end - 72
    )
    assert drained
    check_audio(tmp_path / "wet-send-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)


@pytest.mark.parametrize("channels", [1, 2])
def test_reverb_zero_mix_preserves_the_declared_dry_mapping(
    tmp_path: Path, channels: int
) -> None:
    prepared = effects.prepare(reverb_graph(channels, mix=0), 48000)
    inputs = graph_audio(prepared.definition)
    expected = (
        inputs["main"].copy()
        if channels == 2
        else np.repeat(inputs["main"] / sqrt(2), 2, axis=1)
    )
    stop = 4803
    expected[stop:] = 0
    actions = [audio_effects.StopAction(tick=stop, ordinal=0)]
    for backend in ("numpy", "native"):
        actual = effects.OfflineEffects(prepared, backend).advance(
            inputs, actions, 0, 48000
        )
        check_audio(tmp_path / f"dry-{backend}.wav", actual, expected)
    callback, replay, drained = callback_audio(prepared, inputs, actions, split=2403)
    assert drained
    check_audio(tmp_path / "dry-callback.wav", callback, expected)
    np.testing.assert_array_equal(replay, callback)


def test_reverb_retimes_and_replays_portable_state(tmp_path: Path) -> None:
    prepared = effects.prepare(reverb_graph(), 48000)
    inputs = graph_audio(prepared.definition)
    split, stop = 4798, 9003
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=t,
            ordinal=0,
            processor="room",
            parameter="predelay_seconds",
            value=(t % 113) / 48000,
        )
        for t in range(split - 8, split + 12)
    ]
    actions.extend(
        [
            audio_effects.BypassAction(
                tick=2500, ordinal=0, processor="room", bypassed=True
            ),
            audio_effects.BypassAction(
                tick=2900, ordinal=0, processor="room", bypassed=False
            ),
            audio_effects.ParameterAction(
                tick=3803,
                ordinal=0,
                processor="room",
                parameter="damping_hz",
                value=1200,
                duration_frames=1200,
            ),
            audio_effects.ParameterAction(
                tick=6007,
                ordinal=0,
                processor="room",
                parameter="decay_seconds",
                value=0.2,
                duration_frames=400,
            ),
            audio_effects.InputEndAction(tick=7200, ordinal=0, input="main"),
            audio_effects.StopAction(tick=stop, ordinal=0),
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
            second = effects.OfflineEffects(prepared, target)
            if origin == target:
                initial = second.snapshot()
                invalid = saved.model_copy(deep=True)
                network = invalid.processors["room"].reverb
                assert network is not None
                network.lines[0].pop()
                with pytest.raises(ValueError, match="delay-line snapshot"):
                    second.restore(invalid)
                assert second.snapshot() == initial
            second.restore(saved)
            tail = second.advance(
                {n: a[split:] for n, a in inputs.items()}, after, split, 48000
            )
            actual = np.concatenate((head, tail))
            assert np.any(actual[7200:stop])
            assert not np.any(actual[stop:])
            check_audio(tmp_path / f"network-{origin}-{target}.wav", actual, expected)
            if origin == target:
                np.testing.assert_array_equal(actual, expected)
    callback, replay, drained = callback_audio(prepared, inputs, actions, split=split)
    assert drained
    check_audio(tmp_path / "retime-callback.wav", callback, expected)
    np.testing.assert_array_equal(replay, callback)


def test_reverb_shared_envelfo_modulates_the_network(tmp_path: Path) -> None:
    raw = reverb_graph(predelay=0.001).model_dump(mode="json")
    raw.update(
        envelfos={"motion": {"kind": "lfo", "shape": "sine", "rate": 24}},
        bindings=[{"kind": "envelfo", "name": "motion", "reference": "motion"}],
        modulation={
            "sources": [
                {"name": "motion", "scope": "voice", "minimum": -1, "maximum": 1}
            ],
            "parameters": [
                {
                    "target": {"name": "room", "parameter": "predelay_seconds"},
                    "unit": "seconds",
                    "scope": "voice",
                    "minimum": 0,
                    "maximum": 0.003,
                    "default": 0.001,
                }
            ],
            "routes": [
                {
                    "name": "motion",
                    "source": "motion",
                    "target": {"name": "room", "parameter": "predelay_seconds"},
                    "unit": "seconds",
                    "operation": "add",
                    "points": [
                        {"input": -1, "amount": -0.0005},
                        {"input": 1, "amount": 0.0005},
                    ],
                }
            ],
        },
    )
    prepared = effects.prepare(audio_effects.EffectGraph.model_validate(raw), 48000)
    inputs = graph_audio(prepared.definition)
    actions = [audio_effects.StopAction(tick=9603, ordinal=0)]
    expected = effects.OfflineEffects(prepared).advance(inputs, actions, 0, 48000)
    actual = effects.OfflineEffects(prepared, "native").advance(
        inputs, actions, 0, 48000
    )
    callback, replay, drained = callback_audio(prepared, inputs, actions, split=5003)
    assert drained
    check_audio(tmp_path / "modulated-offline.wav", actual, expected)
    check_audio(tmp_path / "modulated-callback.wav", callback, expected)
    check_audio(tmp_path / "modulated-replay.wav", replay, callback)


@pytest.mark.parametrize("damping", [0.0, 1e-300])
def test_reverb_callback_coefficient_failure_recovers_without_output(
    tmp_path: Path,
    damping: float,
) -> None:
    prepared = effects.prepare(reverb_graph(), 48000)
    inputs = graph_audio(prepared.definition)
    runtime = _native.LiveRuntime.empty(48000, 2, 48000, 64)
    runtime.set_effect_graph(
        *effects.native_live_graph(prepared), 2, input_routes=[[-2]]
    )
    saved = runtime.snapshot()
    action = audio_effects.ParameterAction(
        tick=100, ordinal=0, processor="room", parameter="damping_hz", value=3000
    )
    encoded = effects.native_live_actions(prepared, [action], 0, 48000)
    encoded[0, 4] = damping
    runtime.submit_effects(encoded)
    actual = np.ones((48000, 2))
    with pytest.raises(ValueError, match="reverb"):
        runtime.process_into(actual, [inputs["main"]])
    check_audio(tmp_path / "coefficient-failure.wav", actual, np.zeros_like(actual))
    runtime.restore(saved)
    assert not runtime.failed()
    stop = [audio_effects.StopAction(tick=4903, ordinal=0)]
    runtime.submit_effects(effects.native_live_actions(prepared, stop, 0, 48000))
    runtime.process_into(actual, [inputs["main"]])
    expected = effects.OfflineEffects(prepared).advance(inputs, stop, 0, 48000)
    check_audio(tmp_path / "coefficient-recovery.wav", actual, expected)

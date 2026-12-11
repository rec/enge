from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_effects import graph_input
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects
from waveshaper_oracle import waveshaper_audio

from enge import _native, effects


@pytest.mark.parametrize("kind", ["rectifier", "lofi"])
def test_allpass_effect_filters_both_channels_and_replays_its_tail(
    tmp_path: Path, kind: Literal["rectifier", "lofi"]
) -> None:
    rate = 48000
    processor = (
        audio_effects.Rectifier(name="rectify", amount=0.75)
        if kind == "rectifier"
        else audio_effects.Lofi(name="lofi", bit_reduction=97, decimation=70)
    )
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [processor],
        rate,
    )
    prepared = effects.prepare(graph, rate)
    input_end = 4800
    source = np.empty((rate, 2))
    source[:input_end] = [0.25, -0.25] if kind == "rectifier" else [0.5, -0.5]
    source[input_end:] = 0
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main")
    ]
    offline = effects.OfflineEffects(prepared, "numpy")
    expected = offline.advance({"main": source}, actions, 0, rate)
    assert offline.drained
    np.testing.assert_array_equal(expected[:2], np.zeros((2, 2)))
    levels = [0.25, 0.125] if kind == "rectifier" else [2 / 3, -2 / 3]
    np.testing.assert_allclose(
        expected[3200:3328], np.broadcast_to(levels, (128, 2)), rtol=0, atol=3e-8
    )
    assert np.any(expected[input_end + 1 : input_end + 80])
    assert not np.any(expected[-128:])

    split = input_end + 37
    first = effects.OfflineEffects(prepared, "numpy")
    head = first.advance({"main": source[:split]}, actions, 0, split)
    saved = effects.EffectSnapshot.model_validate_json(
        first.snapshot().model_dump_json()
    )
    restored = effects.OfflineEffects(prepared, "native")
    restored.restore(saved)
    tail = restored.advance({"main": source[split:]}, [], split, rate)
    assert restored.drained
    check_audio(
        tmp_path / f"{kind}-portable.wav", np.concatenate((head, tail)), expected
    )
    actual, replay, drained = callback_audio(
        prepared, {"main": source}, actions, split=split
    )
    assert drained
    check_audio(tmp_path / f"{kind}-native.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


@pytest.mark.parametrize("curve", ["soft", "hard", "fold", "half_wave", "full_wave"])
@pytest.mark.parametrize("bias", [0.0, 0.4])
def test_waveshaper_matches_independent_oversampling_and_drains(
    tmp_path: Path,
    curve: Literal["soft", "hard", "fold", "half_wave", "full_wave"],
    bias: float,
) -> None:
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.Waveshaper(
                name="shape",
                curve=curve,
                drive=3,
                bias=bias,
                output_gain_db=-3,
                mix=0.6,
            )
        ],
        48000,
    )
    prepared = effects.prepare(graph, 48000)
    assert prepared.latency_frames == 48
    time = np.arange(48000) / 48000
    source = np.column_stack(
        (1.3 * np.cos(2 * np.pi * 997 * time), 0.9 * np.sin(2 * np.pi * 13001 * time))
    )
    input_end = 2000
    source[input_end:] = 0
    drain_at = input_end + 96
    expected = np.zeros_like(source)
    expected[48 : input_end + 48] = 0.4 * source[:input_end]
    expected[:drain_at] += 0.6 * waveshaper_audio(source[:drain_at], 3, bias, -3, curve)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main")
    ]
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance({"main": source}, actions, 0, 48000)
        assert renderer.drained
        assert renderer.stopped_at == drain_at
        check_audio(tmp_path / f"oversampled-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(
        prepared, {"main": source}, actions, split=1237
    )
    assert drained
    check_audio(tmp_path / "oversampled-callback.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


@pytest.mark.parametrize("origin,target", [("numpy", "native"), ("native", "numpy")])
def test_waveshaper_aligns_branch_audio_controls_and_portable_state(
    tmp_path: Path,
    origin: Literal["numpy", "native"],
    target: Literal["numpy", "native"],
) -> None:
    graph = audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        inputs=[graph_input()],
        processors=[
            audio_effects.Waveshaper(name="first", mix=0),
            audio_effects.Waveshaper(name="second", mix=0),
            audio_effects.Multiply(name="product", mix=0),
        ],
        connections=[
            audio_effects.Connection(
                processor="first",
                port="input",
                source=audio_effects.InputSource(input="main"),
            ),
            audio_effects.Connection(
                processor="second",
                port="input",
                source=audio_effects.ProcessorSource(processor="first"),
            ),
            audio_effects.Connection(
                processor="product",
                port="carrier",
                source=audio_effects.ProcessorSource(processor="second"),
            ),
            audio_effects.Connection(
                processor="product",
                port="modulator",
                source=audio_effects.InputSource(input="main"),
            ),
        ],
        output=audio_effects.ProcessorSource(processor="product"),
        maximum_block_frames=48000,
    )
    prepared = effects.prepare(graph, 48000)
    assert prepared.latency_frames == 96
    frames, change, input_end = 2000, 600, 1600
    source = np.column_stack(
        [np.cos(np.arange(frames) * f / 48000) for f in (631, 997)]
    )
    source[input_end:] = 0
    delayed = np.concatenate((np.zeros((96, 2)), source[:-96]))
    expected = delayed.copy()
    expected[change + 96 :] = delayed[change + 96 :] ** 2
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=change, ordinal=0, processor="product", parameter="mix", value=1
        ),
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main"),
    ]
    first = effects.OfflineEffects(prepared, origin)
    head = first.advance({"main": source[:37]}, [], 0, 37)
    saved = effects.EffectSnapshot.model_validate_json(
        first.snapshot().model_dump_json()
    )
    second = effects.OfflineEffects(prepared, target)
    if target == "native":
        before = second.snapshot()
        for field in ("alignment", "control", "fir"):
            invalid = saved.model_copy(deep=True)
            if field == "alignment":
                invalid.processors["product"].alignment["modulator"].history.pop()
            elif field == "control":
                invalid.processors["first"].control_delays["0"].history.pop()
            else:
                state = invalid.processors["first"].waveshaper
                assert state is not None
                state.histories[0].pop()
            with pytest.raises(ValueError, match="snapshot|compensation"):
                second.restore(invalid)
            assert second.snapshot() == before
    second.restore(saved)
    tail = second.advance({"main": source[37:]}, actions, 37, frames)
    assert second.drained
    actual = np.concatenate((head, tail))
    padding = ((0, 48000 - frames), (0, 0))
    expected_wav = np.pad(expected, padding)
    check_audio(
        tmp_path / "aligned-portable.wav", np.pad(actual, padding), expected_wav
    )
    if origin == "native":
        callback, replay, drained = callback_audio(
            prepared, {"main": np.pad(source, padding)}, actions, split=813
        )
        assert drained
        check_audio(tmp_path / "aligned-callback.wav", callback, expected_wav)
        np.testing.assert_array_equal(replay, callback)


def test_waveshaper_control_changes_follow_their_dsp_stage(tmp_path: Path) -> None:
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [audio_effects.Waveshaper(name="shape", drive=2)],
        48000,
    )
    prepared = effects.prepare(graph, 48000)
    time = np.arange(48000)
    source = np.column_stack(
        [0.8 * np.sin(2 * np.pi * f * time / 48000) for f in (997, 9001)]
    )
    drive_at, mix_at, bias_at, gain_at, bypass_at, input_end = (
        400,
        1100,
        1600,
        2300,
        3000,
        3600,
    )
    source[input_end:] = 0
    drive = 2 + 3 * np.clip((time - drive_at) / 512, 0, 1)
    bias = 0.4 * np.clip((time - bias_at) / 512, 0, 1)
    output_db = -6 * np.clip((time - gain_at) / 64, 0, 1)
    mix = 1 - 0.5 * np.clip((time - mix_at - 48) / 64, 0, 1)
    bypass = 1 - np.clip((time - bypass_at - 48) / 64, 0, 1)
    wet = waveshaper_audio(source, drive, bias, output_db)
    dry = np.concatenate((np.zeros((48, 2)), source[:-48]))
    expected = (1 - mix * bypass)[:, None] * dry + (mix * bypass)[:, None] * wet
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=t,
            ordinal=0,
            processor="shape",
            parameter=p,
            value=v,
            duration_frames=d,
        )
        for t, p, v, d in [
            (drive_at, "drive", 5, 512),
            (mix_at, "mix", 0.5, 64),
            (bias_at, "bias", 0.4, 512),
            (gain_at, "output_gain_db", -6, 64),
        ]
    ]
    actions.extend(
        [
            audio_effects.BypassAction(
                tick=bypass_at, ordinal=0, processor="shape", bypassed=True
            ),
            audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main"),
        ]
    )
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance({"main": source}, actions, 0, 48000)
        assert renderer.drained
        check_audio(tmp_path / f"controls-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(
        prepared, {"main": source}, actions, split=1847
    )
    assert drained
    check_audio(tmp_path / "controls-callback.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


def test_oversampling_reduces_the_third_harmonic_foldback(tmp_path: Path) -> None:
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [audio_effects.Waveshaper(name="shape", curve="hard", drive=4)],
        48000,
    )
    source = np.column_stack([np.sin(2 * np.pi * 11000 * np.arange(96000) / 48000)] * 2)
    actual = effects.process_audio(
        effects.prepare(graph, 48000), {"main": source}, [], backend="native"
    )
    expected = waveshaper_audio(source, 4, curve="hard")
    check_audio(tmp_path / "alias-reduction.wav", actual, expected)
    spectrum = np.abs(np.fft.rfft(actual[-48000:, 0]))
    naive = np.abs(np.fft.rfft(np.clip(4 * source[-48000:, 0], -1, 1)))
    assert spectrum[15000] < 0.1 * naive[15000]
    assert spectrum[11000] > 0.5 * naive[11000]


def test_native_snapshot_rejects_a_different_fixed_curve() -> None:
    runtimes: list[_native.LiveRuntime] = []
    curves: list[Literal["soft", "fold"]] = ["soft", "fold"]
    for curve in curves:
        prepared = effects.prepare(
            effects.serial_graph(
                audio_effects.AttachmentScope.master,
                graph_input(),
                [audio_effects.Waveshaper(name="shape", curve=curve)],
                997,
            ),
            48000,
        )
        runtime = _native.LiveRuntime.empty(48000, 2, 997, 64)
        runtime.set_effect_graph(
            *effects.native_live_graph(prepared), 2, input_routes=[[-2]]
        )
        runtimes.append(runtime)
    with pytest.raises(ValueError, match="[Ss]napshot"):
        runtimes[1].restore(runtimes[0].snapshot())


@pytest.mark.parametrize("failure", ["gain", "input", "curve"])
@pytest.mark.parametrize("curve", ["soft", "fold"])
def test_waveshaper_callback_failure_can_restore(
    tmp_path: Path, failure: str, curve: Literal["soft", "fold"]
) -> None:
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            *(
                [audio_effects.Gain(name="input-gain", gain_db=20)]
                if failure == "input"
                else []
            ),
            audio_effects.Waveshaper(name="shape", curve=curve),
        ],
        48000,
    )
    prepared = effects.prepare(graph, 48000)
    source = np.column_stack(
        [0.2 * np.sin(np.arange(48000) * f / 48000) for f in (631, 997)]
    )
    runtime = _native.LiveRuntime.empty(48000, 2, 48000, 64)
    runtime.set_effect_graph(
        *effects.native_live_graph(prepared), 2, input_routes=[[-2]]
    )
    saved = runtime.snapshot()
    if failure == "gain":
        action = audio_effects.ParameterAction(
            tick=12003,
            ordinal=0,
            processor="shape",
            parameter="output_gain_db",
            value=7000,
        )
        runtime.submit_effects(
            effects.native_live_actions(prepared, [action], 0, 48000)
        )
    elif failure == "curve":
        runtime.submit_effects(np.array([[12003, 0, 0, 5, 2, 0]], dtype=np.float64))
    actual = np.zeros_like(source)
    frames = 1 if failure == "input" else 48000
    actual[:frames] = 1
    with pytest.raises(ValueError, match="waveshaper"):
        runtime.process_into(
            actual[:frames], [np.full((1, 2), 1e308) if failure == "input" else source]
        )
    assert runtime.failed()
    check_audio(tmp_path / "gain-failure.wav", actual, np.zeros_like(actual))
    runtime.restore(saved)
    assert not runtime.failed()
    runtime.process_into(actual, [source])
    expected = waveshaper_audio(
        source * (10 if failure == "input" else 1), 1, curve=curve
    )
    check_audio(tmp_path / "gain-recovery.wav", actual, expected)


def test_waveshaper_aligns_a_mono_detector_with_stereo_audio(tmp_path: Path) -> None:
    graph = audio_effects.EffectGraph(
        scope=audio_effects.AttachmentScope.master,
        inputs=[
            graph_input(),
            audio_effects.GraphInput(
                name="detector",
                channels=["mono"],
                source=audio_effects.HostStream(stream="detector"),
            ),
        ],
        processors=[
            audio_effects.Waveshaper(name="shape", mix=0),
            audio_effects.Compressor(
                name="duck",
                threshold_db=-6,
                ratio=2,
                knee_db=0,
                attack_seconds=0,
                release_seconds=0,
            ),
        ],
        connections=[
            audio_effects.Connection(
                processor="shape",
                port="input",
                source=audio_effects.InputSource(input="detector"),
            ),
            audio_effects.Connection(
                processor="duck",
                port="input",
                source=audio_effects.InputSource(input="main"),
            ),
            audio_effects.Connection(
                processor="duck",
                port="detector",
                source=audio_effects.ProcessorSource(processor="shape"),
            ),
        ],
        output=audio_effects.ProcessorSource(processor="duck"),
        maximum_block_frames=48000,
    )
    prepared = effects.prepare(graph, 48000)
    assert prepared.latency_frames == 48
    source = np.column_stack(
        [0.3 * np.cos(np.arange(48000) * f / 48000) for f in (631, 997)]
    )
    detector = np.full((48000, 1), 0.25)
    detector_change, threshold_change, input_end = 600, 1100, 1800
    detector[detector_change:] = 1
    source[input_end:] = 0
    detector[input_end:] = 0
    expected = np.concatenate((np.zeros((48, 2)), source[:-48]))
    expected[detector_change + 48 : threshold_change + 48] *= 10 ** (-3 / 20)
    expected[threshold_change + 48 :] *= 10 ** (-6 / 20)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=threshold_change,
            ordinal=0,
            processor="duck",
            parameter="threshold_db",
            value=-12,
        ),
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main"),
        audio_effects.InputEndAction(tick=input_end, ordinal=1, input="detector"),
    ]
    inputs = {"main": source, "detector": detector}
    for backend in ("numpy", "native"):
        renderer = effects.OfflineEffects(prepared, backend)
        actual = renderer.advance(inputs, actions, 0, 48000)
        assert renderer.stopped_at == input_end + 48
        check_audio(tmp_path / f"detector-{backend}.wav", actual, expected)
    actual, replay, drained = callback_audio(prepared, inputs, actions, split=937)
    assert drained
    check_audio(tmp_path / "detector-callback.wav", actual, expected)
    np.testing.assert_array_equal(replay, actual)


def test_waveshaper_delays_granular_freeze_and_preserves_pending_commands(
    tmp_path: Path,
) -> None:
    grain = audio_effects.Granulator(
        name="cloud",
        duration_seconds=0.01,
        density_hz=100,
        lookback_seconds=0.005,
        history_seconds=0.04,
        maximum_grains=4,
    )
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [audio_effects.Waveshaper(name="shape", mix=0), grain],
        48000,
    )
    reference = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [audio_effects.Gain(name="trim"), grain],
        48000,
    )
    source = np.column_stack(
        [0.3 * np.cos(np.arange(48000) * f / 48000) for f in (631, 997)]
    )
    split, input_end = 3928, 7200
    source[input_end:] = 0
    delayed = np.concatenate((np.zeros((48, 2)), source[:-48]))
    actions: list[audio_effects.EffectAction] = [
        audio_effects.FreezeAction(
            tick=3920, ordinal=0, processor="cloud", frozen=True
        ),
        audio_effects.FreezeAction(
            tick=5000, ordinal=0, processor="cloud", frozen=False
        ),
        audio_effects.InputEndAction(tick=input_end, ordinal=0, input="main"),
    ]
    expected = effects.OfflineEffects(effects.prepare(reference, 48000)).advance(
        {"main": delayed},
        [
            a.model_copy(
                update={
                    "tick": a.tick
                    + (96 if isinstance(a, audio_effects.InputEndAction) else 48)
                }
            )
            for a in actions
        ],
        0,
        48000,
    )
    prepared = effects.prepare(graph, 48000)
    for origin in ("numpy", "native"):
        first = effects.OfflineEffects(prepared, origin)
        head = first.advance({"main": source[:split]}, actions[:1], 0, split)
        saved = effects.EffectSnapshot.model_validate_json(
            first.snapshot().model_dump_json()
        )
        assert saved.processors["cloud"].freeze_target
        state = saved.processors["cloud"].granulator
        assert state is not None and not state.frozen
        for target in ("native", "numpy"):
            if origin == target == "numpy":
                continue
            restored = effects.OfflineEffects(prepared, target)
            restored.restore(saved)
            tail = restored.advance({"main": source[split:]}, actions[1:], split, 48000)
            check_audio(
                tmp_path / f"freeze-{origin}-{target}.wav",
                np.vstack([head, tail]),
                expected,
            )
    callback, replay, drained = callback_audio(
        prepared, {"main": source}, actions, split=split
    )
    assert drained
    check_audio(tmp_path / "freeze-callback.wav", callback, expected)
    np.testing.assert_array_equal(replay, callback)

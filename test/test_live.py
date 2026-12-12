from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_effects import gain_graph, graph_input
from test_noise import score as noise_score
from test_noise import trigger as noise_trigger
from test_synth import check_audio
from test_synth import score as synth_score
from ufor import audio_effects
from ufor.control import Clock, TempoMap, TempoPoint
from ufor.envelfo import LFO, Envelope, SampleHold
from ufor.samples import processing
from ufor.segments import Segment
from ufor.synth_trace import prepare as prepare_trace

from enge import _native, effects, live, noise, synth


def native_oscillator_runtime(
    generators: _native.GeneratorBank | None = None,
    *,
    filter_after_amplitude: bool = False,
) -> _native.SynthRuntime:
    if generators is None:
        generators = _native.GeneratorBank(48000, 1, 2, np.empty((0, 4)), [], [], [])
    return _native.SynthRuntime(
        48000,
        0,
        0.5,
        np.array([[1.0, 0.5]]),
        Envelope(
            initial=1,
            segments=[Segment(duration=0, to=1)],
            release=[Segment(duration=0, to=0)],
        ).model_dump_json(),
        (0, 1),
        np.empty((0, 6), dtype=np.float64),
        [],
        generators,
        np.empty((0, 7), dtype=np.float64),
        [1, 0, 1e300, 0, -120000, 120000],
        1,
        filter_after_amplitude=filter_after_amplitude,
    )


def native_noise_runtime() -> _native.SynthRuntime:
    return _native.SynthRuntime.noise(
        48000,
        np.array([[0.25, 1.0]]),
        Envelope(
            initial=1,
            segments=[Segment(duration=0, to=1)],
            release=[Segment(duration=0, to=0)],
        ).model_dump_json(),
        (0, 1),
        np.empty((0, 6), dtype=np.float64),
        [],
        _native.GeneratorBank(48000, 1, 2, np.empty((0, 4)), [], [], []),
        np.empty((0, 7), dtype=np.float64),
        [1, 0, 1e300, 0, -120000, 120000],
        1,
    )


def test_native_synth_accepts_close_stopped_beat_anchors() -> None:
    generators = _native.GeneratorBank(
        48000,
        1,
        2,
        np.array([[0, 1, 0.5, 0.5]]),
        [LFO(rate=1, clock=Clock.beats).model_dump_json()],
        [],
        [],
    )
    tempo_map = TempoMap(
        points=[
            TempoPoint(at_seconds=seconds, beat=index, bpm=120, running=False)
            for index, seconds in enumerate(
                [Fraction(0), Fraction(1, 4_000_000_007), Fraction(1, 4_000_000_003)]
            )
        ]
    )
    generators.set_beat_clock(tempo_map.model_dump_json())
    engine = _native.LiveRuntime([native_oscillator_runtime(generators)], 1, 64, 1)
    assert engine.active_slots(0) == [False]


@pytest.mark.parametrize(
    ("frames", "actions", "batches"),
    [(2**62, 64, 1), (64, 2**62, 1)],
)
def test_native_capacities_are_bounded_before_allocation(
    frames: int, actions: int, batches: int
) -> None:
    with pytest.raises(ValueError, match="capacity overflow"):
        _native.LiveRuntime([native_oscillator_runtime()], frames, actions, batches)


def test_native_live_runtime_owns_sources_queue_scratch_and_snapshot(
    tmp_path: Path,
) -> None:
    oscillator = native_oscillator_runtime()
    white = native_noise_runtime()
    oscillator_start = np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    key = 0xFEDCBA9876543210
    noise_start = np.array(
        [[0, 0, 0, key & 0xFFFF_FFFF, key >> 32, 0.1]], dtype=np.float64
    )
    expected = (
        oscillator.process_actions(48000, 0, 1, 0, oscillator_start)
        + white.process_actions(48000, 0, 1, 0, noise_start)
    ) * 10 ** (-3 / 20)
    runtime = _native.LiveRuntime(
        [native_oscillator_runtime(), native_noise_runtime()], 997, 64, 4
    )
    runtime.set_effect_graph(
        [0],
        np.array([[0, -1]], dtype=np.int64),
        np.array([[-3, 1, 1]], dtype=np.float64),
        1,
        np.empty((0, 7), dtype=np.float64),
        np.empty((0, 4), dtype=np.int64),
        np.empty((0, 3), dtype=np.int64),
        np.empty((0, 5), dtype=np.float64),
        [2, 2],
        0,
        [0.0],
        [["input"]],
        ([], []),
        [],
        4,
    )
    runtime.submit(0, oscillator_start)
    runtime.submit(1, noise_start)
    actual = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        runtime.process_into(actual[start:end])
        if end == 23928:
            snapshot = runtime.snapshot()
    restored = _native.LiveRuntime(
        [native_oscillator_runtime(), native_noise_runtime()], 997, 64, 4
    )
    restored.set_effect_graph(
        [0],
        np.array([[0, -1]], dtype=np.int64),
        np.array([[-3, 1, 1]], dtype=np.float64),
        1,
        np.empty((0, 7), dtype=np.float64),
        np.empty((0, 4), dtype=np.int64),
        np.empty((0, 3), dtype=np.int64),
        np.empty((0, 5), dtype=np.float64),
        [2, 2],
        0,
        [0.0],
        [["input"]],
        ([], []),
        [],
        4,
    )
    restored.restore(snapshot)
    replay = np.empty((48000 - 23928, 2))
    for start in range(0, len(replay), 997):
        restored.process_into(replay[start : start + 997])

    check_audio(tmp_path / "native-live-runtime.wav", actual, expected)
    np.testing.assert_allclose(replay, actual[23928:], atol=0)


def test_native_live_runtime_owns_effect_graph_and_parameter_ramps(
    tmp_path: Path,
) -> None:
    start_action = np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    source = native_oscillator_runtime().process_actions(48000, 0, 1, 0, start_action)
    graph = audio_effects.EffectGraph(
        scope="host",
        owner="live-test",
        inputs=[graph_input()],
        processors=[
            audio_effects.Gain(name="trim", gain_db=-12, mix=0.6),
            audio_effects.Multiply(name="ring", mix=0.4),
            audio_effects.Filter(
                name="low",
                filters=[
                    processing.ResonantFilter(
                        name="stage", response="lowpass", cutoff_hz=1500, q=0.7
                    )
                ],
                mix=0.75,
                bypass_fade_frames=128,
            ),
        ],
        connections=[
            audio_effects.Connection(
                processor="trim",
                port="input",
                source=audio_effects.InputSource(input="main"),
            ),
            audio_effects.Connection(
                processor="ring",
                port="carrier",
                source=audio_effects.InputSource(input="main"),
            ),
            audio_effects.Connection(
                processor="ring",
                port="modulator",
                source=audio_effects.ProcessorSource(processor="trim"),
            ),
            audio_effects.Connection(
                processor="low",
                port="input",
                source=audio_effects.ProcessorSource(processor="ring"),
            ),
        ],
        output=audio_effects.ProcessorSource(processor="low"),
        maximum_block_frames=997,
    )
    prepared = effects.prepare(graph, 48000)
    duration = 257
    runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
    runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
    runtime.submit(0, start_action)
    gain_action = audio_effects.ParameterAction(
        tick=32,
        ordinal=0,
        processor="trim",
        parameter="gain_db",
        value=0,
        duration_frames=duration,
    )
    bypass_action = audio_effects.BypassAction(
        tick=4000, ordinal=0, processor="low", bypassed=True
    )
    actions: list[audio_effects.EffectAction] = [
        gain_action,
        bypass_action,
        audio_effects.StopAction(tick=7003, ordinal=0),
    ]
    expected = effects.process_audio(
        prepared, {"main": source}, actions, backend="numpy"
    )
    actual = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        batch = [a for a in actions if start <= a.tick < end]
        if batch:
            runtime.submit_effects(
                effects.native_live_actions(prepared, batch, start, end)
            )
        runtime.process_into(actual[start:end])

    check_audio(tmp_path / "native-live-effects.wav", actual, expected)


def test_native_restore_requires_same_filter_order() -> None:
    before = native_oscillator_runtime()
    after = native_oscillator_runtime(filter_after_amplitude=True)
    with pytest.raises(ValueError, match="different synth runtime"):
        after.restore(before.snapshot())


@pytest.mark.parametrize("capacity,batches", [(64, 2), (128, 1)])
def test_rejected_block_publishes_no_partial_actions(
    capacity: int, batches: int
) -> None:
    runtime = _native.LiveRuntime(
        [native_oscillator_runtime(), native_oscillator_runtime()],
        64,
        capacity,
        batches,
    )
    rows = np.zeros((65, 6))
    with pytest.raises(ValueError, match="capacity|queue is full"):
        runtime.submit_block({0: rows[:1], 1: rows}, None)
    runtime.snapshot()
    with pytest.raises(ValueError, match="capacity|queue is full"):
        runtime.submit(0, rows)
    runtime.snapshot()
    runtime.submit(0, rows[:1])
    with pytest.raises(ValueError, match="capacity|queue is full"):
        runtime.submit(0, rows[:64])


@pytest.mark.parametrize("failure", ["block", "generator"])
def test_native_live_runtime_latches_failure_and_zeros_later_blocks(
    failure: str,
) -> None:
    generators = _native.GeneratorBank(
        48000,
        1,
        2,
        np.array([[0, 1, 0.5, 0.5]], dtype=np.float64),
        [LFO(rate=3, scope="instrument").model_dump_json()],
        [],
        [],
    )
    runtime = _native.LiveRuntime([native_oscillator_runtime(generators)], 64, 64, 2)
    actions = np.array([[64, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    if failure == "generator":
        actions = np.array([[0, 8, 0, 1, 1e300, 0]], dtype=np.float64)
    runtime.submit(0, actions)
    output = np.ones((64, 2))
    message = {
        "block": "runtime block",
        "generator": "Native EnveLFO: rational time exceeds the signed 64-bit range",
    }[failure]
    with np.testing.assert_raises_regex(ValueError, message):
        runtime.process_into(output)
    assert runtime.failed()
    np.testing.assert_array_equal(output, np.zeros_like(output))
    output.fill(1)
    runtime.process_into(output)
    np.testing.assert_array_equal(output, np.zeros_like(output))


@pytest.mark.parametrize("mismatch", ["source", "effects"])
def test_rejected_live_restore_preserves_all_source_state(
    tmp_path: Path, mismatch: str
) -> None:
    def make_runtime(incompatible: bool = False) -> _native.LiveRuntime:
        second = (
            native_noise_runtime()
            if incompatible and mismatch == "source"
            else native_oscillator_runtime()
        )
        runtime = _native.LiveRuntime(
            [native_oscillator_runtime(), second], 48000, 64, 2
        )
        if mismatch == "effects":
            runtime.set_effect_graph(
                [0],
                np.array([[0, -1]], dtype=np.int64),
                np.array([[0, 1, 1]], dtype=float),
                0 if incompatible else 1,
                np.empty((0, 7)),
                np.empty((0, 4), dtype=np.int64),
                np.empty((0, 3), dtype=np.int64),
                np.empty((0, 5)),
                [2, 2],
                0,
                [0.0],
                [["input"]],
                ([], []),
                [],
                2,
            )
        return runtime

    runtime = make_runtime()
    runtime.submit(0, np.array([[0, 0, 0, 440, 0.2, 0]], dtype=float))
    runtime.process_into(np.empty((64, 2)))
    saved = runtime.snapshot()
    incompatible = make_runtime(True)
    incompatible.submit(0, np.array([[0, 0, 0, 220, 0.2, 0]], dtype=float))
    incompatible.process_into(np.empty((64, 2)))
    queued = np.array([[0, 3, 0, 660, 0.2, 0]], dtype=float)
    runtime.submit(0, queued)
    with pytest.raises(ValueError, match="different"):
        runtime.restore(incompatible.snapshot())

    reference = make_runtime()
    reference.restore(saved)
    reference.submit(0, queued)
    expected = np.empty((48000, 2))
    actual = np.empty_like(expected)
    reference.process_into(expected)
    runtime.process_into(actual)
    check_audio(tmp_path / "rejected-restore.wav", actual, expected)


@pytest.mark.parametrize("failure", ["source", "effects"])
def test_live_restore_recovers_partial_render_and_discards_abandoned_actions(
    tmp_path: Path, failure: str
) -> None:
    def make_runtime() -> _native.LiveRuntime:
        runtime = _native.LiveRuntime(
            [native_oscillator_runtime() for _ in range(3)], 48000, 64, 2
        )
        runtime.set_effect_graph(
            [0],
            np.array([[0, -1]], dtype=np.int64),
            np.array([[0, 1, 1]], dtype=float),
            1,
            np.empty((0, 7)),
            np.empty((0, 4), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            np.empty((0, 5)),
            [2, 2],
            0,
            [0.0],
            [["input"]],
            ([], []),
            [],
            2,
        )
        return runtime

    runtime = make_runtime()
    runtime.submit(0, np.array([[0, 0, 0, 440, 0.2, 0]], dtype=float))
    runtime.process_into(np.empty((64, 2)))
    saved = runtime.snapshot()
    runtime.submit(0, np.array([[0, 3, 0, 880, 0.2, 0]], dtype=float))
    runtime.submit(2, np.array([[0, 0, 0, 660, 0.2, 0]], dtype=float))
    if failure == "source":
        runtime.submit(1, np.array([[64, 0, 0, 220, 0.2, 0]], dtype=float))
    else:
        runtime.submit_effects(np.array([[64, 0, 0, 0, -6, 0]], dtype=float))
    output = np.ones((64, 2))
    with pytest.raises(ValueError, match="block"):
        runtime.process_into(output)
    assert runtime.failed()
    assert not np.any(output)

    with pytest.raises(ValueError, match="Restore failed"):
        runtime.submit(0, np.array([[0, 3, 0, 220, 0.2, 0]], dtype=float))
    with pytest.raises(ValueError, match="Restore failed"):
        runtime.submit_effects(np.array([[0, 0, 0, 0, -60, 0]], dtype=float))
    output.fill(1)
    runtime.process_into(output)
    assert not np.any(output)
    runtime.restore(saved)
    assert not runtime.failed()
    runtime.snapshot()

    reference = make_runtime()
    reference.restore(saved)
    expected = np.empty((48000, 2))
    actual = np.empty_like(expected)
    reference.process_into(expected)
    runtime.process_into(actual)
    check_audio(tmp_path / "recovered-live.wav", actual, expected)


def test_live_restore_rejects_a_failed_snapshot() -> None:
    runtime = _native.LiveRuntime(
        [native_oscillator_runtime(), native_oscillator_runtime()], 64, 64, 2
    )
    saved = runtime.snapshot()
    for source in range(2):
        runtime.submit(source, np.array([[0, 0, 0, 12000, 1e308, 0]], dtype=float))
    with pytest.raises(ValueError, match="Non-finite live runtime output"):
        runtime.process_into(np.ones((64, 2)))
    with pytest.raises(ValueError, match="failed live snapshot"):
        runtime.restore(runtime.snapshot())
    assert runtime.failed()
    runtime.restore(saved)
    assert not runtime.failed()


def test_native_live_runtime_batches_prepared_actions() -> None:
    runtime = _native.LiveRuntime([native_oscillator_runtime()], 64, 128, 2)

    runtime.submit(0, np.zeros((65, 6), dtype=np.float64))

    with np.testing.assert_raises_regex(ValueError, "queued actions"):
        runtime.snapshot()


def test_native_live_runtime_owns_bounded_granulator_state(tmp_path: Path) -> None:
    start_action = np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    source = native_oscillator_runtime().process_actions(48000, 0, 1, 0, start_action)
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.Granulator(
                name="cloud",
                duration_seconds=0.015,
                density_hz=90,
                lookback_seconds=0.025,
                playback_ratio=1.25,
                position_jitter_seconds=0.003,
                history_seconds=0.06,
                maximum_grains=3,
                mix=0.8,
            )
        ],
        997,
    )
    prepared = effects.prepare(graph, 48000)
    actions: list[audio_effects.EffectAction] = [
        audio_effects.FreezeAction(
            tick=18000, ordinal=0, processor="cloud", frozen=True
        ),
        audio_effects.ParameterAction(
            tick=19000,
            ordinal=0,
            processor="cloud",
            parameter="density_hz",
            value=140,
            duration_frames=7000,
        ),
        audio_effects.FreezeAction(
            tick=30000, ordinal=0, processor="cloud", frozen=False
        ),
    ]
    expected = effects.process_audio(
        prepared,
        {"main": source},
        actions,
        backend="native",
        block_frames=997,
    )

    def make_runtime() -> _native.LiveRuntime:
        runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
        runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
        return runtime

    runtime = make_runtime()
    runtime.submit(0, start_action)
    actual = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        block_actions = [a for a in actions if start <= a.tick < end]
        if block_actions:
            runtime.submit_effects(
                effects.native_live_actions(prepared, block_actions, start, end)
            )
        runtime.process_into(actual[start:end])
        if end == 23928:
            snapshot = runtime.snapshot()
    restored = make_runtime()
    restored.restore(snapshot)
    replay = np.empty((48000 - 23928, 2))
    for start in range(23928, 48000, 997):
        end = min(start + 997, 48000)
        block_actions = [a for a in actions if start <= a.tick < end]
        if block_actions:
            restored.submit_effects(
                effects.native_live_actions(prepared, block_actions, start, end)
            )
        restored.process_into(replay[start - 23928 : end - 23928])

    check_audio(tmp_path / "native-live-granulator.wav", actual, expected)
    np.testing.assert_allclose(replay, actual[23928:], atol=0)


def test_native_live_runtime_owns_tap_delay_state(tmp_path: Path) -> None:
    start_action = np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    source = native_oscillator_runtime().process_actions(48000, 0, 1, 0, start_action)
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.TapDelay(
                name="echo",
                delay_seconds=0.003,
                maximum_delay_seconds=0.01,
                feedback=0.6,
            )
        ],
        997,
    )
    prepared = effects.prepare(graph, 48000)
    action = audio_effects.ParameterAction(
        tick=12000,
        ordinal=0,
        processor="echo",
        parameter="feedback",
        value=0.3,
        duration_frames=64,
    )
    expected = effects.process_audio(
        prepared, {"main": source}, [action], block_frames=997
    )

    def make_runtime() -> _native.LiveRuntime:
        runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
        runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
        return runtime

    runtime = make_runtime()
    runtime.submit(0, start_action)
    actual = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        if start <= action.tick < end:
            runtime.submit_effects(
                effects.native_live_actions(prepared, [action], start, end)
            )
        runtime.process_into(actual[start:end])
        if end == 23928:
            snapshot = runtime.snapshot()
    restored = make_runtime()
    restored.restore(snapshot)
    replay = np.empty((48000 - 23928, 2))
    for start in range(23928, 48000, 997):
        end = min(start + 997, 48000)
        restored.process_into(replay[start - 23928 : end - 23928])

    check_audio(tmp_path / "native-live-tap-delay.wav", actual, expected)
    np.testing.assert_allclose(replay, actual[23928:], atol=0)


@pytest.mark.parametrize("waveform", ["sine", "parabolic"])
def test_native_live_runtime_owns_modulated_delay_state(
    tmp_path: Path, waveform: str
) -> None:
    start_action = np.array([[0, 0, 0, 220, 0.2, 0]], dtype=np.float64)
    source = native_oscillator_runtime().process_actions(48000, 0, 1, 0, start_action)
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.ModulatedDelay(
                name="movement",
                base_delay_seconds=0.003,
                depth_seconds=0.001,
                maximum_delay_seconds=0.005,
                rate_hz=5,
                waveform=waveform,
                channel_phase_offsets=[0, 0.5],
                feedback=0.3,
            )
        ],
        997,
    )
    prepared = effects.prepare(graph, 48000)
    action = audio_effects.ParameterAction(
        tick=12000,
        ordinal=0,
        processor="movement",
        parameter="rate_hz",
        value=8,
        duration_frames=64,
    )
    expected = effects.process_audio(
        prepared, {"main": source}, [action], block_frames=997
    )
    runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
    runtime.set_effect_graph(*effects.native_live_graph(prepared), 4)
    runtime.submit(0, start_action)
    actual = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        if start <= action.tick < end:
            runtime.submit_effects(
                effects.native_live_actions(prepared, [action], start, end)
            )
        runtime.process_into(actual[start:end])

    check_audio(tmp_path / "native-live-modulated-delay.wav", actual, expected)


def test_native_live_runtime_owns_sample_asset_and_traversal(tmp_path: Path) -> None:
    frames = np.arange(96000)
    audio = np.sin(2 * np.pi * frames * 220 / 48000)[:, None]
    buffer = _native.SampleBuffer(audio)

    def make_runtime() -> tuple[_native.LiveRuntime, int]:
        runtime = _native.LiveRuntime([native_oscillator_runtime()], 997, 64, 4)
        source = runtime.add_sample(
            _native.SampleTraversal(
                buffer,
                '{"name":"slice","asset":"audio","end_frame":96000}',
                "{}",
                48000,
            ),
            np.array([[1.0, 0.5]]),
            Envelope(
                initial=1,
                segments=[Segment(duration=0, to=1)],
                release=[Segment(duration=0, to=0)],
            ).model_dump_json(),
            0,
            2,
            4,
            ([], np.empty((0, 1, 2)), np.empty((1, 0, 2))),
            False,
        )
        return runtime, source

    runtime, source = make_runtime()
    runtime.submit(source, np.array([[0, 0, 0, 48000, 0.2, 0]]))
    actual = np.empty((48000, 2))
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        runtime.process_into(actual[start:end])
        if end == 23928:
            snapshot = runtime.snapshot()
    restored, _ = make_runtime()
    restored.restore(snapshot)
    replay = np.empty((48000 - 23928, 2))
    for start in range(0, len(replay), 997):
        restored.process_into(replay[start : start + 997])

    expected = audio[:48000] * np.array([[0.2, 0.1]])
    check_audio(tmp_path / "native-live-sample.wav", actual, expected)
    np.testing.assert_allclose(replay, actual[23928:], atol=0)


@pytest.mark.parametrize(
    ("step", "offset", "message"),
    [
        (3, 0, "advance farther than the explicit repeat span"),
        (1, 1, "no onset offsets"),
    ],
)
def test_live_repeat_rejects_unsupported_cursor_inputs(
    step: int, offset: int, message: str
) -> None:
    rate = 48000
    runtime = _native.LiveRuntime([native_oscillator_runtime()], 64, 64, 4)
    source = runtime.add_sample(
        _native.SampleTraversal(
            _native.SampleBuffer(np.ones((8, 1))),
            '{"name":"slice","asset":"audio","end_frame":8}',
            "{}",
            rate,
            additional_plays=1,
            repeat_span_frames=2,
        ),
        np.array([[1.0, 0.5]]),
        Envelope(
            initial=1,
            segments=[Segment(duration=0, to=1)],
            release=[Segment(duration=0, to=0)],
        ).model_dump_json(),
        0,
        2,
        4,
        ([], np.empty((0, 1, 2)), np.empty((1, 0, 2))),
        False,
    )
    runtime.submit(source, np.array([[0, 0, 0, step * rate, 1, offset]], dtype=float))
    output = np.ones((64, 2))
    with pytest.raises(ValueError, match=message):
        runtime.process_into(output)
    assert runtime.failed()
    np.testing.assert_array_equal(output, 0)


@pytest.mark.parametrize("cancel", [1, 5])
def test_native_sample_generators_follow_audible_start_and_snapshot(
    tmp_path: Path, cancel: int
) -> None:
    audio = np.sin(2 * np.pi * np.arange(96000) * 220 / 48000)[:, None]
    buffer = _native.SampleBuffer(audio)

    def make_generators(sample_hold_key: int) -> _native.GeneratorBank:
        return _native.GeneratorBank(
            48000,
            1,
            4,
            np.array([[0, 1, 0.5, 0.5]], dtype=np.float64),
            [LFO(rate=3).model_dump_json()],
            [
                Envelope(
                    segments=[Segment(duration="1/4s", to=1.0)],
                    release=[Segment(duration="1/8s", to=0.0)],
                ).model_dump_json(),
                SampleHold(minimum=0.5, maximum=1.0).model_dump_json(),
            ],
            [(0, 1, False, None), (0, 1, False, sample_hold_key)],
        )

    generators = make_generators(123)
    identity = (0, [(0.0, 0.0), (1.0, 1.0)])
    maps = [[identity], [identity, identity], [], []]
    controls = np.array([[0.25, 0, 0, 0, 0, 1]], dtype=np.float64)
    parameters = [1, 0, 1e300, 0, -120000, 120000] * 2

    def make_runtime(bank: _native.GeneratorBank) -> tuple[_native.LiveRuntime, int]:
        runtime = _native.LiveRuntime.empty(48000, 1, 997, 64)
        source = runtime.add_sample(
            _native.SampleTraversal(
                buffer,
                '{"name":"slice","asset":"audio","end_frame":96000}',
                "{}",
                48000,
            ),
            np.ones((1, 1)),
            Envelope(
                initial=1,
                segments=[Segment(duration=0, to=1)],
                release=[Segment(duration="1/8 s", to=0)],
            ).model_dump_json(),
            0,
            1,
            4,
            ([], np.empty((0, 1, 2)), np.empty((1, 0, 2))),
            False,
        )
        runtime.set_sample_controls(
            source, controls, [(0, 1)], parameters, [identity], 1, [], []
        )
        runtime.set_sample_generators(source, bank, maps)
        return runtime, source

    reference = _native.SynthRuntime(
        48000,
        0,
        0.5,
        np.ones((1, 1)),
        Envelope(
            initial=1,
            segments=[Segment(duration=0, to=1)],
            release=[Segment(duration="1/8 s", to=0)],
        ).model_dump_json(),
        (0, 1),
        controls,
        [(0, 1)],
        generators,
        np.empty((0, 7)),
        parameters,
        1,
    )
    reference.set_route_maps(0, [identity])
    for kind, mappings in enumerate(maps, 1):
        reference.set_route_maps(kind, mappings)
    actions = np.array(
        [
            [23, 16, 0, 111, 0, 0],
            [23, 0, 0, 48000, 0.5, 0],
            [23, 6, 0, 257, 0, 0],
            [100, cancel, 0, 100, 0, 0],
            [400, 16, 0, 456, 0, 0],
            [400, 0, 0, 48000, 0.5, 0],
            [400, 6, 0, 257, 0, 0],
            [5000, 13, 0, 0, 0, 0],
            [6000, 13, 0, 0, 1, 0],
            [9000, 15, 0, 0, 4, 0],
            [24000, 1, 0, 0, 0, 0],
            [32000, 16, 0, 789, 0, 0],
            [32000, 0, 0, 48000, 0.5, 0],
            [32000, 6, 0, 500, 0, 0],
        ],
        dtype=np.float64,
    )
    reference_actions = actions[(actions[:, 1] != 6) & (actions[:, 0] >= 400)].copy()
    for row in reference_actions:
        if row[1] >= 12:
            row[1] -= 4
        elif row[1] == 0:
            row[0] += 257 if row[0] == 400 else 500
            row[3] = 220
    expected = reference.process_actions(48000, 0, 1, 0, reference_actions)

    def render(
        runtime: _native.LiveRuntime, source: int, start: int, end: int, block: int
    ) -> np.ndarray:
        output = np.empty((end - start, 1))
        for frame in range(start, end, block):
            stop = min(frame + block, end)
            rows = actions[(actions[:, 0] >= frame) & (actions[:, 0] < stop)].copy()
            rows[:, 0] -= frame
            if len(rows):
                runtime.submit(source, rows)
            runtime.process_into(output[frame - start : stop - start])
        return output

    runtime, source = make_runtime(generators)
    first = render(runtime, source, 0, 64, 997)
    pending = runtime.snapshot()
    middle = render(runtime, source, 64, 12000, 997)
    sounding = runtime.snapshot()
    last = render(runtime, source, 12000, 48000, 997)
    actual = np.concatenate([first, middle, last])
    check_audio(tmp_path / "native-sample-generators.wav", actual, expected)
    for frame, snapshot in ((64, pending), (12000, sounding)):
        restored, source = make_runtime(generators)
        restored.restore(snapshot)
        replay = render(restored, source, frame, 48000, 257)
        np.testing.assert_array_equal(replay, actual[frame:])
    incompatible, _ = make_runtime(make_generators(124))
    with pytest.raises(ValueError, match="different live sample source"):
        incompatible.restore(sounding)


def test_live_sources_are_exclusive_and_rejected_blocks_are_retryable() -> None:
    definition = synth.prepare(synth_score())
    source = synth.PersistentSynth(definition)
    with pytest.raises(synth.EngineError, match="distinct"):
        live.LiveEngine({"a": source, "b": source})
    engine = live.LiveEngine({"a": source})
    with pytest.raises(synth.EngineError, match="fresh"):
        live.NativeLiveEngine({"a": source}, 64)
    end = audio_effects.InputEndAction(tick=0, ordinal=0, input="main")
    with pytest.raises(synth.EngineError, match="no effect chain"):
        engine.advance({"a": []}, [end], 0, 64)
    assert engine.frame == source.frame == 0
    engine.advance({"a": []}, [], 0, 64)


def test_closed_native_owners_can_outlive_the_worker() -> None:
    def prepare_and_close() -> tuple[live.NativeLiveEngine, effects.OfflineEffects]:
        engine = live.NativeLiveEngine(
            {"tone": synth.PersistentSynth(synth.prepare(synth_score()))}, 64
        )
        renderer = effects.OfflineEffects(
            effects.prepare(gain_graph(), 48000), "native"
        )
        engine.close()
        renderer.close()
        return engine, renderer

    with ThreadPoolExecutor(max_workers=1) as pool:
        engine, renderer = pool.submit(prepare_and_close).result()
    for owner in (engine, renderer):
        with pytest.raises(synth.EngineError, match="closed"):
            owner.snapshot()


def test_native_rejected_late_source_leaves_first_source_retryable() -> None:
    score = synth_score()
    definition = synth.prepare(score)
    first = synth.PersistentSynth(definition)
    engine = live.NativeLiveEngine(
        {"a": first, "b": synth.PersistentSynth(definition)}, 64
    )
    actions = prepare_trace(
        score.body, [noise_trigger().model_copy(update={"pitch_hz": 220})], seed=0
    ).actions
    invalid = [a.model_copy(update={"tick": 64}) for a in actions]
    output = np.empty((64, 2))
    with pytest.raises(synth.EngineError, match="interval"):
        engine.advance_into({"a": actions, "b": invalid}, [], 0, 64, output)
    assert engine.snapshot().frame == 0
    assert not first.voices
    engine.advance_into({"a": actions, "b": []}, [], 0, 64, output)
    assert engine.frame == first.frame == 64


@pytest.mark.parametrize("native", [False, True])
def test_rejected_composite_restore_keeps_both_sources_at_current_frame(
    native: bool,
) -> None:
    definition = synth.prepare(synth_score())
    sources = {n: synth.PersistentSynth(definition) for n in ("a", "b")}
    engine = live.NativeLiveEngine(sources, 64) if native else live.LiveEngine(sources)
    original = engine.snapshot()
    empty = {"a": [], "b": []}
    engine.advance_into(empty, [], 0, 64, np.empty((64, 2)))
    original.source_states["b"] = synth.PersistentSynth(
        definition, action_capacity=1
    ).snapshot()
    with pytest.raises(synth.EngineError, match="action capacity"):
        engine.restore(original)
    assert engine.frame == sources["a"].frame == sources["b"].frame == 64
    with pytest.raises(synth.EngineError, match="frame"):
        engine.restore(original.model_copy(update={"frame": 32}))
    engine.advance_into(empty, [], 64, 128, np.empty((64, 2)))


def test_live_engine_mixes_heterogeneous_sources_and_restores(tmp_path: Path) -> None:
    synth_document = synth_score()
    noise_document = noise_score()
    synth_actions = prepare_trace(
        synth_document.body,
        [noise_trigger().model_copy(update={"pitch_hz": 220})],
        seed=0,
    ).actions
    noise_actions = prepare_trace(
        noise_document.body, [noise_trigger()], seed=19
    ).actions
    synth_definition = synth.prepare(synth_document)
    noise_definition = noise.prepare(noise_document)
    dry = synth.OfflineSynth(synth_definition, "native").advance(
        synth_actions, 0, 48000
    ) + noise.OfflineNoise(noise_definition, "native").advance(noise_actions, 0, 48000)
    prepared_effects = effects.prepare(gain_graph(-3), 48000)
    expected = effects.OfflineEffects(prepared_effects, "native").advance(
        {"main": dry}, [], 0, 48000
    )
    engine = live.LiveEngine(
        {
            "tone": synth.PersistentSynth(synth_definition, voices=2),
            "noise": noise.PersistentNoise(noise_definition, voices=2),
        },
        effects.OfflineEffects(prepared_effects, "native"),
    )
    chunks = []
    boundaries = [0, 997, 24001, 48000]
    all_actions = {"tone": synth_actions, "noise": noise_actions}
    for start, end in zip(boundaries, boundaries[1:], strict=False):
        chunks.append(
            engine.advance(
                {
                    n: [a for a in actions if start <= a.tick < end]
                    for n, actions in all_actions.items()
                },
                [],
                start,
                end,
            )
        )
        if end == 24001:
            snapshot = engine.snapshot()
    actual = np.concatenate(chunks)
    restored = live.LiveEngine(
        {
            "tone": synth.PersistentSynth(synth_definition, voices=2),
            "noise": noise.PersistentNoise(noise_definition, voices=2),
        },
        effects.OfflineEffects(prepared_effects, "native"),
    )
    restored.restore(snapshot)
    replay = restored.advance({"tone": [], "noise": []}, [], 24001, 48000)

    check_audio(tmp_path / "live-engine.wav", actual, expected)
    np.testing.assert_allclose(replay, actual[24001:], atol=0)

    native = live.NativeLiveEngine(
        {
            "tone": synth.PersistentSynth(synth_definition, voices=2),
            "noise": noise.PersistentNoise(noise_definition, voices=2),
        },
        997,
        prepared_effects,
    )
    native_audio = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        native.advance_into(
            {
                n: [a for a in source_actions if start <= a.tick < end]
                for n, source_actions in all_actions.items()
            },
            [],
            start,
            end,
            native_audio[start:end],
        )
        if end == 23928:
            native_snapshot = native.snapshot()
    restored_native = live.NativeLiveEngine(
        {
            "tone": synth.PersistentSynth(synth_definition, voices=2),
            "noise": noise.PersistentNoise(noise_definition, voices=2),
        },
        997,
        prepared_effects,
    )
    restored_native.restore(native_snapshot)
    native_replay = np.empty((48000 - 23928, 2))
    for start in range(23928, 48000, 997):
        end = min(start + 997, 48000)
        restored_native.advance_into(
            {"tone": [], "noise": []},
            [],
            start,
            end,
            native_replay[start - 23928 : end - 23928],
        )

    check_audio(tmp_path / "native-live-engine.wav", native_audio, expected)
    np.testing.assert_allclose(native_replay, native_audio[23928:], atol=0)

from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_effects import graph_input
from test_mixer import mixer_graph
from test_noise import trigger
from test_synth import check_audio, score
from ufor import audio_effects, instrument_trace
from ufor.synth_trace import prepare

from enge import effects, live, synth


def insert(name: str, processor: audio_effects.Processor) -> effects.PreparedEffects:
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.instrument,
        graph_input(),
        [processor],
        48000,
        owner=name,
    )
    return effects.prepare(graph, 48000)


def test_taps_and_unaffected_sources_align_with_longest_insert(tmp_path: Path) -> None:
    graph = mixer_graph()
    graph.inputs[1] = graph_input(
        "b", audio_effects.InstrumentStream(instrument="one", tap="pre_effect")
    )
    graph.inputs[2] = graph_input(
        "c", audio_effects.InstrumentStream(instrument="one", tap="post_effect")
    )
    master = effects.prepare(graph, 48000)
    attachments = {
        "one": insert("one", audio_effects.Gain(name="trim", gain_db=-6)),
        "two": insert(
            "two",
            audio_effects.Limiter(name="look", ceiling_db=0, lookahead_seconds=0.005),
        ),
    }
    automation: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=117,
            ordinal=0,
            processor="trim",
            parameter="gain_db",
            value=-12,
            duration_frames=0,
        ),
        audio_effects.StopAction(tick=4017, ordinal=1),
    ]
    host = np.column_stack((np.zeros(48000), np.sin(np.arange(48000) * 0.01)))
    dry = compare_renderers(tmp_path, attachments, automation, master, host)
    wet = dry["one"] * 10 ** (-6 / 20)
    wet[117:] *= 10 ** (-6 / 20)
    expected = np.zeros_like(host)
    expected[240:] = (dry["one"] + dry["two"] + dry["three"] + host * 10 ** (-6 / 20))[
        :-240
    ]
    expected[240:4017] += 2 * wet[: 4017 - 240]
    check_audio(tmp_path / "aligned.wav", dry["mix"], expected)


@pytest.mark.parametrize("stop", [False, True])
def test_input_end_drains_echo_and_restores_during_tail(
    tmp_path: Path, stop: bool
) -> None:
    echo = insert(
        "one",
        audio_effects.TapDelay(
            name="echo", delay_seconds=0.001, maximum_delay_seconds=0.01, feedback=0.5
        ),
    )
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=41, ordinal=0, input="main")
    ]
    if stop:
        actions.append(audio_effects.StopAction(tick=200, ordinal=1))
    dry = compare_renderers(tmp_path, {"one": echo}, actions)
    expected = np.zeros_like(dry["one"])
    for i in range(1, 1000):
        expected[i * 48 : i * 48 + 41] = dry["one"][:41] * 0.5 ** (i - 1)
    if stop:
        expected[200:] = 0
    check_audio(tmp_path / "echo.wav", dry["mix"], expected, atol=2e-12)


def compare_renderers(
    tmp_path: Path,
    attachments: dict[str, effects.PreparedEffects],
    automation: list[audio_effects.EffectAction],
    master: effects.PreparedEffects | None = None,
    host: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    definition = synth.prepare(score())
    events: dict[str, list[instrument_trace.TraceAction]] = {
        n: list(
            prepare(
                score().body, [trigger().model_copy(update={"pitch_hz": hz})], seed=0
            ).actions
        )
        for n, hz in (("one", 220), ("two", 330), ("three", 440))
        if master or n == "one"
    }
    dry = {
        n: synth.OfflineSynth(definition).advance(batch, 0, 48000)
        for n, batch in events.items()
    }

    def offline(backend: Literal["numpy", "native"]) -> live.LiveEngine:
        return live.LiveEngine(
            {n: synth.OfflineSynth(definition, backend) for n in events},
            effects.OfflineEffects(master, backend) if master else None,
            instrument_effects=attachments,
            backend=backend,
        )

    def callback(size: int) -> live.NativeLiveEngine:
        return live.NativeLiveEngine(
            {n: synth.PersistentSynth(definition, voices=2) for n in events},
            size,
            master,
            instrument_effects=attachments,
        )

    reference = offline("numpy")
    expected = reference.advance(
        events,
        [],
        0,
        48000,
        {"d": host} if host is not None else None,
        instrument_effect_actions={"one": automation},
    )
    for mode in ("native", "live"):
        engine = offline("native") if mode == "native" else callback(127)
        assert (
            engine.latency_frames == reference.latency_frames == (240 if master else 0)
        )
        actual = np.empty_like(expected)
        start = 0
        for boundary, size in [(1, 1), (173, 127), (48000, 512)]:
            if start == 173:
                if isinstance(engine, live.NativeLiveEngine):
                    state = engine.snapshot()
                    engine.close()
                    engine = callback(512)
                    engine.restore(state)
                else:
                    saved = engine.snapshot()
                    engine = offline("native")
                    engine.restore(saved)
            while start < boundary:
                end = min(start + size, boundary)
                engine.advance_into(
                    {n: batch if not start else [] for n, batch in events.items()},
                    [],
                    start,
                    end,
                    actual[start:end],
                    {"d": host[start:end]} if host is not None else None,
                    instrument_effect_actions={
                        "one": [a for a in automation if start <= a.tick < end]
                    },
                )
                start = end
        check_audio(tmp_path / f"{mode}.wav", actual, expected)
    return {**dry, "mix": expected}


def test_reject_incompatible_attachments_before_owning_source() -> None:
    source = synth.PersistentSynth(synth.prepare(score()))
    graph = insert("one", audio_effects.Gain(name="trim", gain_db=-6))
    for invalid, message in [
        (insert("other", audio_effects.Gain(name="trim", gain_db=0)), "owner"),
        (effects.prepare(graph.definition, 44100), "sample rate"),
        (graph.model_copy(update={"channels": ["right", "left"]}), "channel layout"),
    ]:
        with pytest.raises(synth.EngineError, match=message):
            live.NativeLiveEngine(
                {"one": source}, 127, instrument_effects={"one": invalid}
            )
    engine = live.NativeLiveEngine(
        {"one": source}, 127, instrument_effects={"one": graph}
    )
    with pytest.raises(synth.EngineError, match="unattached"):
        engine.advance_into(
            {"one": []},
            [],
            0,
            1,
            np.empty((1, 2)),
            instrument_effect_actions={"other": []},
        )
    assert engine.snapshot().frame == 0
    other = live.NativeLiveEngine(
        {"one": synth.PersistentSynth(synth.prepare(score()))},
        512,
        instrument_effects={
            "one": insert("one", audio_effects.Gain(name="trim", gain_db=0))
        },
    )
    with pytest.raises(ValueError, match="Different instrument effect"):
        engine.restore(other.snapshot())
    engine.snapshot()

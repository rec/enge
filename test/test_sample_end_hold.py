from math import ceil, log
from pathlib import Path

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.samples import instrument

from enge import live, sample_instrument, sampler


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize(
    ("length", "step", "repeat_span"),
    [(8, 1, None), (8, 0.875, None), (2, 1, None), (8, 1, 3), (8, 0.875, 3)],
)
def test_sample_end_holds_the_last_knot_and_captures_release_on_its_tick(
    tmp_path: Path, direction: str, length: int, step: float, repeat_span: int | None
) -> None:
    rate = 48000
    start_frame = 3
    start = 31
    repeats = 2 if repeat_span is not None else 0
    held = ceil((repeats * (repeat_span or 0) + length - 2) / step)
    edge = start + held
    raw = sample_score(frames=rate).model_dump(mode="json")
    raw["body"]["slices"][0].update(
        start_frame=start_frame, end_frame=start_frame + length
    )
    slot = raw["body"]["slots"][0]
    slot["playback"].update(
        direction=direction,
        mode="one_shot",
        end_hold_release_time_constant_seconds="1/6000 s",
    )
    if repeat_span is not None:
        slot["playback"].update(
            mode="while_held", play_count=repeats + 1, repeat_span_frames=repeat_span
        )
    slot["envelope"] = {
        "initial": 0.2,
        "segments": [{"duration": "1/3000 s", "to": 0.8}],
        "release": [
            {
                "kind": "exponential_approach",
                "asymptote": 0,
                "time_constant": "0.1 s",
                "threshold": 0.01,
                "transition_to": 0,
                "transition_seconds": "0.0001 s",
            }
        ],
    }
    source = np.linspace(0.125, 0.5, length)
    asset = np.zeros((rate, 2))
    asset[start_frame : start_frame + length, 0] = (
        source[::-1] if direction == "backward" else source
    )
    definition = sample_instrument.prepare(
        instrument.SampleInstrumentScore.model_validate(raw), {"asset": asset}
    )
    events = [onset(frame=start, pitch=440 * step).model_copy(update={"controls": {}})]
    actions = sample_instrument.prepare_trace(
        definition.document.body, events, 0
    ).actions
    expected = np.zeros((rate, 2))
    positions = np.arange(held) * step
    if repeat_span is not None:
        positions -= np.minimum(positions // repeat_span, repeats) * repeat_span
    expected[start:edge, 0] = np.interp(positions, np.arange(length), source) * (
        0.2 + 0.6 * np.arange(held) / 16
    )
    captured = 0.2 + 0.6 * held / 16
    elapsed = np.arange(rate - edge) / rate
    duration = round((8 / rate) * log(captured / 0.01) * 1e9) / 1e9
    expected[edge:, 0] = source[-1] * np.where(
        elapsed < duration,
        captured * np.exp(log(0.01 / captured) * elapsed / duration),
        0.01 * np.maximum(0, 1 - (elapsed - duration) / 0.0001),
    )
    expected[:, 1] = 0.25 * expected[:, 0]

    before = [a for a in actions if a.tick < edge]
    at_or_after = [a for a in actions if a.tick >= edge]
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(definition, backend)
        head = renderer.advance(before, 0, edge)
        pending = renderer.snapshot()
        pending = type(pending).model_validate_json(pending.model_dump_json())
        if held:
            assert pending.voices[0].renderer.source.terminal_at == held
            assert pending.voices[0].renderer.source.plays_remaining == 0
        first_held = renderer.advance(at_or_after, edge, edge + 3)
        releasing = renderer.snapshot()
        rest = renderer.advance([], edge + 3, rate)
        tail = np.concatenate([first_held, rest])
        check_audio(
            tmp_path / f"end-hold-{backend}.wav", np.concatenate([head, tail]), expected
        )
        assert renderer.snapshot().voices == []
        renderer.restore(pending)
        np.testing.assert_allclose(
            renderer.advance(at_or_after, edge, rate), tail, rtol=0, atol=1e-15
        )
        renderer.restore(releasing)
        np.testing.assert_array_equal(renderer.advance([], edge + 3, rate), rest)
        if direction == "forward" and step == 0.875:
            sample = definition.samples["sample"]
            direct = sampler.SampleVoiceRenderer.start(
                pending.voices[0].renderer.definition, sample, backend=backend
            )
            check_audio(
                tmp_path / f"end-hold-direct-{backend}.wav",
                direct.render(sample, rate),
                np.roll(expected, -start, axis=0),
            )

    persistent = sample_instrument.PersistentSampler(definition)
    engine = live.NativeLiveEngine({"sample": persistent}, rate)
    actual = np.empty_like(expected)
    if repeat_span is None:
        engine.advance_into({"sample": before}, [], 0, edge, actual[:edge])
    else:
        before_restart = start + ceil(repeat_span / step) - 1
        engine.advance_into(
            {"sample": before}, [], 0, before_restart, actual[:before_restart]
        )
        live_repeating = engine.snapshot()
        engine.advance_into(
            {"sample": []}, [], before_restart, edge, actual[before_restart:edge]
        )
        engine.restore(live_repeating)
        repeated = np.empty_like(actual[before_restart:edge])
        engine.advance_into({"sample": []}, [], before_restart, edge, repeated)
        np.testing.assert_array_equal(repeated, actual[before_restart:edge])
    saved = engine.snapshot()
    engine.advance_into(
        {"sample": at_or_after}, [], edge, edge + 3, actual[edge : edge + 3]
    )
    live_releasing = engine.snapshot()
    engine.advance_into({"sample": []}, [], edge + 3, rate, actual[edge + 3 :])
    check_audio(tmp_path / "end-hold-live.wav", actual, expected)
    engine.restore(saved)
    replay = np.empty_like(actual[edge:])
    engine.advance_into({"sample": at_or_after}, [], edge, rate, replay)
    np.testing.assert_array_equal(replay, actual[edge:])
    engine.restore(live_releasing)
    engine.advance_into({"sample": []}, [], edge + 3, rate, replay[3:])
    np.testing.assert_array_equal(replay[3:], actual[edge + 3 :])

from math import log
from pathlib import Path

import numpy as np
import pytest
from test_dynamic_synth import change, onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.events import Release
from ufor.instrument_trace import RetirementCause, VoiceRetirement
from ufor.samples import instrument
from ufor.samples.enums import LoopMode

from enge import live, sample_instrument


@pytest.mark.parametrize("mode", [LoopMode.until_release, LoopMode.through_release])
def test_choke_captures_and_shortens_release_with_existing_loop_exit(
    tmp_path: Path, mode: LoopMode
) -> None:
    rate = 48000
    raw = sample_score(frames=8000).model_dump(mode="json")
    body = raw["body"]
    body["settings"].update(controls={"pedal": {}}, sustain={"control": "pedal"})
    body["slices"][0].update(
        end_frame=7200,
        loop={"start_frame": 200, "end_frame": 700, "mode": mode},
    )
    body["slices"].append(
        {"name": "silent", "asset": "asset", "start_frame": 7200, "end_frame": 8000}
    )
    body["slices"].append({"name": "unlooped", "asset": "asset", "end_frame": 7200})
    victim = body["slots"][0]
    body["slots"].append(
        {
            **victim,
            "name": "choker",
            "slice": "silent",
            "mapping": {**victim["mapping"], "lowest_key": 70, "highest_key": 70},
            "chokes": [
                {
                    "group": "victims",
                    "mode": "release",
                    "release_time_constant_seconds": 0.008,
                }
            ],
        }
    )
    victim["mapping"].update(lowest_key=69, highest_key=69)
    victim.update(
        choke_group="victims",
        envelope={
            "segments": [{"duration": 0, "to": 1}],
            "release": [
                {
                    "kind": "exponential_approach",
                    "asymptote": 0,
                    "time_constant": 0.08,
                    "threshold": 0.1,
                    "transition_to": 0,
                    "transition_seconds": 0.001,
                }
            ],
        },
    )
    for name, key, slice_name, playback in (
        ("one-shot", 71, "unlooped", {"mode": "one_shot"}),
        ("delayed", 72, victim["slice"], {"start_delay_seconds": "1/20 s"}),
    ):
        body["slots"].append(
            {
                **victim,
                "name": name,
                "slice": slice_name,
                "mapping": {**victim["mapping"], "lowest_key": key, "highest_key": key},
                "playback": playback,
            }
        )
    score = instrument.SampleInstrumentScore.model_validate(raw)
    source = np.arange(8000, dtype=np.float64) / 20000
    source[7200:] = 0
    prepared = sample_instrument.prepare(
        score, {"asset": np.column_stack((source, np.zeros_like(source)))}
    )
    actions = sample_instrument.prepare_trace(
        prepared,
        [
            onset(0, "first", pitch=440).model_copy(update={"controls": {}}),
            change(300, 1, "pedal", scope="part"),
            onset(401, "second", pitch=440).model_copy(update={"controls": {}}),
            Release(tick=601, ordinal=0, part="main", trigger_id="first"),
            onset(661, "shot", pitch=440).model_copy(
                update={"controls": {}, "key": 71}
            ),
            onset(701, "delayed", pitch=440).model_copy(
                update={"controls": {}, "key": 72}
            ),
            Release(tick=811, ordinal=0, part="main", trigger_id="shot"),
            onset(961, "choker", pitch=440).model_copy(
                update={"controls": {}, "key": 70}
            ),
            change(1100, 0, "pedal", scope="part"),
        ],
        seed=0,
    ).actions
    chokes = [a for a in actions if isinstance(a, VoiceRetirement)]
    assert [(a.tick, a.cause, a.release_time_constant_seconds) for a in chokes] == [
        (961, RetirementCause.choke, 0.008)
    ] * 4
    actions.extend(
        VoiceRetirement(
            tick=tick,
            ordinal=i,
            voice_id=a.voice_id,
            cause=RetirementCause.choke,
            action="release",
            release_time_constant_seconds=seconds,
        )
        for tick, seconds in [(1300, 0.004), (1400, 0.05)]
        for i, a in enumerate(chokes)
    )

    frames = np.arange(rate)
    level = np.ones(rate)
    duration = round(0.008 * log(10) * 1e9) / 1e9
    level[961:1300] = np.exp(log(0.1) * (frames[961:1300] - 961) / (rate * duration))
    entry = float(np.exp(log(0.1) * (1300 - 961) / (rate * duration)))
    duration = round(0.004 * log(entry / 0.1) * 1e9) / 1e9
    elapsed = (frames[1300:] - 1300) / rate
    level[1300:] = np.where(
        elapsed < duration,
        entry * np.exp(log(0.1 / entry) * elapsed / duration),
        0.1 * np.clip(1 - (elapsed - duration) / 0.001, 0, 1),
    )
    expected = np.zeros((rate, 2))
    for start in (0, 401, 661):
        age = frames[start:] - start
        cursor = age
        if start != 661:
            cursor = np.where(age < 700, age, 200 + (age - 200) % 500)
            if mode == LoopMode.until_release:
                cursor[961 - start :] = cursor[961 - start] + frames[961:] - 961
        values = source[np.minimum(cursor, 7999)] * level[start:]
        expected[start:] += values[:, None] * [1, 0.25]

    before, split = 960, 1308
    head_actions = [a for a in actions if a.tick < before]
    choke_actions = [a for a in actions if before <= a.tick < split]
    tail_actions = [a for a in actions if a.tick >= split]
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        head = renderer.advance(head_actions, 0, before)
        before_choke = renderer.snapshot()
        middle = renderer.advance(choke_actions, before, split)
        snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
            renderer.snapshot().model_dump_json()
        )
        tail = renderer.advance(tail_actions, split, rate)
        check_audio(
            tmp_path / f"choke-{backend}.wav",
            np.concatenate([head, middle, tail]),
            expected,
        )
        renderer.restore(snapshot)
        replay = np.concatenate(
            [
                renderer.advance(tail_actions, split, 1600),
                renderer.advance([], 1600, rate),
            ]
        )
        np.testing.assert_allclose(replay, tail, rtol=0, atol=1e-15)
        renderer.restore(before_choke)
        np.testing.assert_array_equal(
            renderer.advance(choke_actions, before, split), middle
        )

    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared)}, rate
    )
    actual = np.empty_like(expected)
    engine.advance_into({"sample": head_actions}, [], 0, before, actual[:before])
    before_choke = engine.snapshot()
    engine.advance_into(
        {"sample": choke_actions}, [], before, split, actual[before:split]
    )
    saved = engine.snapshot()
    engine.advance_into({"sample": tail_actions}, [], split, rate, actual[split:])
    check_audio(tmp_path / "choke-live.wav", actual, expected)
    engine.restore(saved)
    replay = np.empty_like(actual[split:])
    engine.advance_into(
        {"sample": tail_actions}, [], split, 1600, replay[: 1600 - split]
    )
    engine.advance_into({"sample": []}, [], 1600, rate, replay[1600 - split :])
    np.testing.assert_array_equal(replay, actual[split:])
    engine.restore(before_choke)
    middle = np.empty_like(actual[before:split])
    engine.advance_into({"sample": choke_actions}, [], before, split, middle)
    np.testing.assert_array_equal(middle, actual[before:split])

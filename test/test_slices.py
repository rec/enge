from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_rubberband import dominant_frequency
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.control import TempoMap, TempoPoint
from ufor.events import Trigger
from ufor.samples.instrument import SampleInstrumentScore
from ufor.samples.processing import ChannelRoute

from enge import live, sample_instrument, sampler, slices
from enge.synth import EngineError


def test_stretched_slot_follows_tempo_from_delayed_onset(
    tmp_path: Path, rubberband: object
) -> None:
    raw = sample_score(frames=24032).model_dump(mode="json")
    raw["body"]["slices"][0]["start_frame"] = 32
    slot = raw["body"]["slots"][0]
    slot.update(
        stretch_beats="1 beat",
        preserve_attack_frames=480,
        playback={"mode": "one_shot", "start_delay_seconds": "1/8 s"},
    )
    score = SampleInstrumentScore.model_validate(raw)
    sample = np.zeros((24032, 2))
    sample[32:, 0] = 0.4 * np.cos(2 * np.pi * 220 * np.arange(24000) / 48000)
    prepared = sample_instrument.prepare(score, {"asset": sample})
    tempo = TempoMap(
        points=[
            TempoPoint(at_seconds=0, beat=0, bpm=120),
            TempoPoint(at_seconds=Fraction(1, 2), beat=1, bpm=60),
        ]
    )
    trigger = Trigger(
        tick=6000, ordinal=0, part="main", trigger_id="pad", key=81, pitch_hz=880
    )
    actions = sample_instrument.prepare_trace(
        prepared, [trigger], 0, tempo_map=tempo
    ).actions
    with pytest.raises(EngineError, match="offline only"):
        sample_instrument.PersistentSampler(prepared, tempo_map=tempo)
    with pytest.raises(EngineError, match="tempo map"):
        sample_instrument.OfflineSampler(prepared)
    # Actual onset is 0.25 seconds. The first half beat takes 0.25 s
    # and the remaining half takes 0.5 s, ending exactly at frame 48000.
    reference = sample_instrument.OfflineSampler(prepared, tempo_map=tempo)
    expected = reference.advance(list(actions), 0, 50000)
    np.testing.assert_array_equal(expected[:12000], 0)
    np.testing.assert_array_equal(expected[12000:12240, 0], sample[32:512:2, 0])
    assert dominant_frequency(expected[18000:42000, 0]) == pytest.approx(440, abs=3)
    np.testing.assert_array_equal(expected[48000:], 0)
    split = 14567
    player = sample_instrument.OfflineSampler(prepared, "native", tempo_map=tempo)
    output = np.empty_like(expected)
    output[:split] = player.advance(list(actions), 0, split)
    snapshot = sample_instrument.SamplerSnapshot.model_validate_json(
        player.snapshot().model_dump_json()
    )
    voice = snapshot.voices[0].renderer
    assert isinstance(voice, sampler.SampleVoiceRenderer)
    assert voice.definition.slice.end_frame == 36000
    restored = sample_instrument.OfflineSampler(prepared, "native", tempo_map=tempo)
    restored.restore(snapshot)
    for start in range(split, len(output), 731):
        end = min(start + 731, len(output))
        output[start:end] = restored.advance([], start, end)
    assert not restored.snapshot().voices
    check_audio(tmp_path / "beat-slot.wav", output, expected)


def test_stretch_target_must_leave_at_least_one_tail_frame() -> None:
    raw = sample_score(frames=48000).model_dump(mode="json")
    raw["body"]["slots"][0].update(
        stretch_beats="1/100 beats",
        preserve_attack_frames=240,
        playback={"mode": "one_shot", "start_delay_seconds": "1/2 s"},
    )
    prepared = sample_instrument.prepare(
        SampleInstrumentScore.model_validate(raw), {"asset": np.zeros((48000, 2))}
    )
    tempo = TempoMap(points=[TempoPoint(at_seconds=0, beat=0, bpm=120)])
    trigger = Trigger(
        tick=0, ordinal=0, part="main", trigger_id="pad", key=69, pitch_hz=440
    )
    actions = sample_instrument.prepare_trace(
        prepared, [trigger], 0, tempo_map=tempo
    ).actions
    player = sample_instrument.OfflineSampler(prepared, tempo_map=tempo)
    with pytest.raises(EngineError, match="too short"):
        player.advance(list(actions), 0, 1024)
    assert player.frame == 0 and not player.snapshot().pending


def test_edited_boundaries_play_without_stretching(tmp_path: Path) -> None:
    audio = np.zeros((48000, 2))
    audio[24000] = [0.9, -0.5]
    pads = slices.suggest_markers(audio)
    assert pads == [0, 24000, 48000]
    pads[1] -= 20
    check_pads(tmp_path, audio, pads)


def test_drum_pads_follow_tempo_change_and_preserve_attacks(
    tmp_path: Path, rubberband: object
) -> None:
    time = np.arange(24000) / 48000
    hit = 0.6 * np.exp(-5 * time) * np.cos(2 * np.pi * 220 * time)
    drum = np.tile(hit, 2)
    source = np.column_stack([drum, -drum])
    markers = slices.suggest_markers(source)
    assert markers == [0, 24000, 48000]
    tempo = TempoMap(
        points=[
            TempoPoint(at_seconds=0, beat=0, bpm=120),
            TempoPoint(at_seconds=Fraction(1, 2), beat=1, bpm=80),
        ]
    )
    audio, pads = slices.stretch_loop(
        source, markers, list(map(Fraction, range(3))), tempo, pitch=2
    )
    assert pads == [0, 24000, 60000]
    for start in pads[:-1]:
        np.testing.assert_array_equal(audio[start : start + 480], source[:480])
    assert abs(dominant_frequency(audio[30000:54000, 0]) - 440) < 3
    check_pads(tmp_path, audio, pads)


def check_pads(tmp_path: Path, audio: np.ndarray, pads: list[int]) -> None:
    routes = [
        ChannelRoute(input="a", output="left", gain=1),
        ChannelRoute(input="b", output="right", gain=1),
    ]
    raw = sample_score(frames=len(audio)).model_dump(mode="json")
    raw["body"] = slices.slice_body("asset", pads, routes).model_dump(mode="json")
    score = SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(score, {"asset": audio})
    split = len(audio) - pads[1]
    actions = sample_instrument.prepare_trace(
        prepared,
        [
            Trigger(tick=0, ordinal=0, part="main", trigger_id="second", key=37),
            Trigger(tick=split, ordinal=0, part="main", trigger_id="first", key=36),
        ],
        seed=1,
    ).actions
    expected = np.roll(audio, -pads[1], axis=0)
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        check_audio(
            tmp_path / f"pads-{backend}.wav",
            renderer.advance(list(actions), 0, len(audio)),
            expected,
        )
    engine = live.NativeLiveEngine(
        {"pads": sample_instrument.PersistentSampler(prepared)}, 1024
    )
    result = np.empty_like(audio)
    for start in range(0, len(audio), 1024):
        end = min(start + 1024, len(audio))
        engine.advance_into(
            {"pads": [a for a in actions if start <= a.tick < end]},
            [],
            start,
            end,
            result[start:end],
        )
    check_audio(tmp_path / "pads-live.wav", result, expected)

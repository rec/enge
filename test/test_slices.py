from fractions import Fraction
from pathlib import Path

import numpy as np
from test_rubberband import dominant_frequency
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.control import TempoMap, TempoPoint
from ufor.events import Trigger
from ufor.samples.instrument import SampleInstrumentScore
from ufor.samples.processing import ChannelRoute

from enge import live, sample_instrument, slices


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

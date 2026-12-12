from pathlib import Path

import numpy as np
from test_synth import check_audio

from enge.restoration import Span, find_crackle, find_pops, repair_pops


def test_quiet_crackle_between_repeated_attacks(tmp_path: Path) -> None:
    frames = np.arange(48000)
    clean = 0.02 * np.sin(2 * np.pi * frames[:, None] * [440, 780] / 48000)
    # Regular ticks, a brush stroke, and unevenly spaced ringing attacks.
    clean[12000:16000:400, 0] += 0.015
    clean[19000:23000, 1] += np.random.default_rng(42).normal(0, 0.008, 4000)
    for onset in (28000, 28510, 29200, 29620):
        clean[onset : onset + 400, 0] += (
            0.05 * np.exp(-frames[:400] / 60) * np.cos(2 * np.pi * frames[:400] / 9)
        )
    clean[41000, 1] -= 0.012
    assert not find_crackle(clean)
    damaged = clean.copy()
    for start, width in ((8166, 1), (8199, 3), (8244, 2), (8459, 4)):
        damaged[start : start + width, 1] -= 0.012
    assert not find_crackle(damaged, threshold=0.02)
    spans = find_crackle(damaged)
    assert len(spans) == 4
    repaired, review = repair_pops(damaged, spans)
    assert not review
    check_audio(tmp_path / "crackle.wav", repaired, clean, atol=1e-9)


def test_repair_ringing_pop_across_boundary_and_edit_quiet_click(
    tmp_path: Path,
) -> None:
    time = np.arange(48000) / 48000
    clean = 0.25 * np.sin(2 * np.pi * time[:, None] * [440, 660])
    clean += 0.06 * np.cos(2 * np.pi * time[:, None] * [1300, 900])
    assert not find_pops(clean)
    damaged = clean.copy()
    damaged[8188:8202, 0] += 0.5
    damaged[8202:8222, 0] += 0.15 * (-0.9) ** np.arange(20)
    damaged[20000, 1] -= 0.7
    damaged[25100:25180, 1] += 0.6
    damaged[35000, 1] += 0.01
    damaged.setflags(write=False)
    spans = find_pops(damaged)
    pop, click, wide = spans
    assert pop.channel == 0 and pop.start <= 8188 and pop.stop >= 8222
    assert click.channel == 1 and click.start <= 20000 < click.stop
    assert wide.channel == 1 and wide.start <= 25100 and wide.stop >= 25180
    spans.append(Span(channel=1, start=35000, stop=35001))
    repaired, review = repair_pops(damaged, spans)
    assert not review
    head, _ = repair_pops(damaged, spans, stop_frame=8192)
    tail, _ = repair_pops(damaged, spans, start_frame=8192)
    np.testing.assert_array_equal(np.vstack([head, tail]), repaired)
    untouched = np.ones_like(clean, dtype=bool)
    for span in spans:
        untouched[span.start : span.stop, span.channel] = False
    np.testing.assert_array_equal(repaired[untouched], damaged[untouched])
    check_audio(tmp_path / "pop.wav", repaired, clean, atol=1e-8)


def test_ambiguous_gaps_stay_unchanged_for_review(tmp_path: Path) -> None:
    audio = np.zeros((48000, 1))
    audio[10000:18000] = 0.4
    audio[20000:30000, 0] = np.random.default_rng(42).normal(0, 0.1, 10000)
    spans = [
        Span(channel=0, start=1, stop=4),
        Span(channel=0, start=9999, stop=10002),
        Span(channel=0, start=25000, stop=25050),
        Span(channel=0, start=35000, stop=35200),
    ]
    for span in spans:
        audio[span.start : span.stop] = 0.9
    repaired, review = repair_pops(audio, spans)
    assert review == spans
    check_audio(tmp_path / "review.wav", repaired, audio)

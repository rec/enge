from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio
from ufor import tx81z

from enge.yamaha import TX81ZEnvelope, TX81ZEnvelopeBank

pytestmark = pytest.mark.release_qualification


@pytest.mark.parametrize("case", range(116))
@pytest.mark.parametrize("native_ticks", [False, True])
def test_tx81z_envelope_matches_pinned_ymfm_through_release(
    tmp_path: Path, case: int, native_ticks: bool
) -> None:
    with np.load(Path(__file__).parent / "data" / "tx81z-envelope.npz") as reference:
        attack, decay, sustain, release, level, scaling, key, reverb = map(
            int, reference["parameters"][case]
        )
        expected = reference[f"case{case}"]
    raw = bytearray(93)
    extra = bytearray(23)
    for i in range(4):
        start = (3 - i) * 13
        raw[start : start + 5] = bytes([attack, decay, sustain, release, level])
        raw[start + 6] = scaling
        extra[(3 - i) * 5 + 4] = i
    voice = tx81z.TX81ZVoice(data=bytes(raw))
    additional = tx81z.TX81ZAdditional(data=bytes(extra))
    bank = TX81ZEnvelopeBank(
        envelopes=[
            TX81ZEnvelope.start(voice.operator(i), additional.operator(i), key, reverb)
            for i in range(1, 5)
        ]
    )
    release_at, total = 24000, 48000
    observe = bank.attenuation_samples
    if native_ticks:
        indices = np.arange(48001) * 3579545 // (64 * 48000)
        release_at, total = int(indices[release_at]), int(indices[total])
        observe = bank.attenuation_ticks
        initial = [e.attenuation for e in bank.envelopes]
    first = observe(release_at)
    bank.release()
    saved = TX81ZEnvelopeBank.model_validate_json(bank.model_dump_json())
    length = total - release_at
    tail = np.concatenate([observe(137), observe(length - 137)])
    raw_rows = np.concatenate([first, tail])
    if native_ticks:
        raw_rows = np.vstack([initial, raw_rows])[indices[:-1]]
    actual = raw_rows >> np.arange(4)
    np.testing.assert_array_equal(actual, expected)
    restored = saved.attenuation_ticks if native_ticks else saved.attenuation_samples
    before_zero_frames = saved.model_dump()
    assert restored(0).shape == (0, 4)
    assert saved.model_dump() == before_zero_frames
    np.testing.assert_array_equal(restored(length), tail)
    assert saved == bank
    # The original profiles cover the distinct envelope shapes. The rate sweeps
    # already compare every attenuation before it is applied to a carrier.
    if case < 8:
        carrier = np.sin(2 * np.pi * np.arange(48000) * 440 / 48000)[:, None]
        check_audio(
            tmp_path / "tx81z-reference-envelope.wav",
            carrier * 2 ** (-actual / 64),
            carrier * 2 ** (-expected / 64),
        )


def test_tx81z_envelope_preserves_large_counter_and_multiple_ticks_per_frame() -> None:
    counter = (1 << 84) - 1
    bank = TX81ZEnvelopeBank(
        envelopes=[
            TX81ZEnvelope(
                rates=[0, 0, 62, 0], sustain=0, shift=i, attenuation=16 * i, stage=2
            )
            for i in range(4)
        ],
        sample_rate=10,
        clock_hz=6000,
        counter=counter,
        remainder=1900,
    )
    one = bank.envelopes[1].model_copy()
    assert one.clock(counter + 1) == 12
    initial = np.arange(4) * 16
    np.testing.assert_array_equal(
        bank.attenuation_samples(3), np.array([initial, initial + 32, initial + 56])
    )
    np.testing.assert_array_equal([e.attenuation for e in bank.envelopes], initial + 80)
    assert bank.counter == counter + 10
    assert bank.remainder == 700

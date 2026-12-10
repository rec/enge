from pathlib import Path
from typing import Literal

import numpy as np
from test_persistent_effects import callback_audio
from test_synth import check_audio
from ufor import audio_effects

from enge import effects


def test_morph_transfers_magnitude_and_replays_both_input_histories(
    tmp_path: Path,
) -> None:
    rate = 48000
    phase = 2 * np.pi * np.arange(rate) / 1024
    carrier = 0.125 * np.column_stack([np.sin(17 * phase), np.cos(29 * phase)])
    modulator = carrier * [-3, -2]
    carrier[19007:] = 0
    modulator[32003:] = 0
    inputs = {"main": carrier, "key": modulator}
    prepared = effects.prepare(
        audio_effects.EffectGraph.model_validate(
            {
                "scope": "master",
                "maximum_block_frames": rate,
                "inputs": [
                    {
                        "name": "main",
                        "channels": ["left", "right"],
                        "source": {"kind": "main"},
                    },
                    {
                        "name": "key",
                        "channels": ["left", "right"],
                        "source": {"kind": "host", "stream": "key"},
                    },
                ],
                "processors": [
                    {"name": "morph", "kind": "spectral_morph", "morph": 0.25},
                ],
                "connections": [
                    {
                        "source": {"kind": "input", "input": "main"},
                        "processor": "morph",
                        "port": "carrier",
                    },
                    {
                        "source": {"kind": "input", "input": "key"},
                        "processor": "morph",
                        "port": "modulator",
                    },
                ],
                "output": {"kind": "processor", "processor": "morph"},
            }
        ),
        rate,
    )
    assert prepared.latency_frames == 1024
    actions: list[audio_effects.EffectAction] = [
        audio_effects.ParameterAction(
            tick=8191,
            ordinal=0,
            processor="morph",
            parameter="morph",
            value=0.5,
            duration_frames=2001,
        ),
        audio_effects.InputEndAction(tick=19007, ordinal=0, input="main"),
        audio_effects.BypassAction(
            tick=25601, ordinal=0, processor="morph", bypassed=True
        ),
        audio_effects.BypassAction(
            tick=27001, ordinal=0, processor="morph", bypassed=False
        ),
        audio_effects.InputEndAction(tick=32003, ordinal=0, input="key"),
    ]
    reference = effects.OfflineEffects(prepared)
    expected = reference.advance(inputs, actions, 0, rate)
    assert reference.drained
    np.testing.assert_allclose(expected[:1024], 0, atol=1e-12)
    start, stop = 4096, 7100
    np.testing.assert_allclose(
        expected[start:stop],
        carrier[start - 1024 : stop - 1024] * [1.5, 1.25],
        atol=1e-12,
    )
    start, stop = 13500, 17000
    np.testing.assert_allclose(
        expected[start:stop],
        carrier[start - 1024 : stop - 1024] * [2.0, 1.5],
        atol=1e-12,
    )
    start, stop = 24000, 25200
    np.testing.assert_allclose(
        expected[start:stop], modulator[start - 1024 : stop - 1024] / 2, atol=1e-12
    )
    assert not np.any(expected[27000:28000])
    assert not np.any(expected[35000:])
    partitions: list[tuple[Literal["numpy", "native"], Literal["numpy", "native"]]] = [
        ("numpy", "native"),
        ("native", "numpy"),
    ]
    split = 19312
    for origin, target in partitions:
        renderer = effects.OfflineEffects(prepared, origin)
        head = renderer.advance(
            {n: a[:split] for n, a in inputs.items()}, actions[:2], 0, split
        )
        resumed = effects.OfflineEffects(prepared, target)
        resumed.restore(
            effects.EffectSnapshot.model_validate_json(
                renderer.snapshot().model_dump_json()
            )
        )
        blocks = [head]
        for start in range(split, rate, 751):
            stop = min(start + 751, rate)
            blocks.append(
                resumed.advance(
                    {n: a[start:stop] for n, a in inputs.items()},
                    [a for a in actions if start <= a.tick < stop],
                    start,
                    stop,
                )
            )
        assert resumed.drained
        check_audio(tmp_path / f"morph-{origin}.wav", np.vstack(blocks), expected)
    actual, replay, drained = callback_audio(prepared, inputs, actions)
    assert drained
    check_audio(tmp_path / "morph-live.wav", actual, expected)
    np.testing.assert_array_equal(actual, replay)

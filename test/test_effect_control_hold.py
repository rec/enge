from pathlib import Path

import numpy as np
from test_modulated_multitap import replay_audio
from ufor import audio_effects


def test_effect_latch_samples_control_at_delivery_and_restores_pending_capture(
    tmp_path: Path,
) -> None:
    rate = 48000
    target = {"name": "gain", "parameter": "gain_db"}
    graph = audio_effects.EffectGraph.model_validate(
        {
            "scope": "master",
            "inputs": [
                {
                    "name": "main",
                    "channels": ["left", "right"],
                    "source": {"kind": "main"},
                }
            ],
            "processors": [{"name": "gain", "kind": "gain", "gain_db": -12}],
            "connections": [
                {
                    "processor": "gain",
                    "port": "input",
                    "source": {"kind": "input", "input": "main"},
                }
            ],
            "output": {"kind": "processor", "processor": "gain"},
            "maximum_block_frames": rate,
            "envelfos": {
                "hold": {
                    "kind": "patch",
                    "envelfos": {
                        "clock": {
                            "kind": "lfo",
                            "rate": "80",
                            "markers": [{"name": "pulse", "position": "1/4"}],
                        },
                        "wave": {"kind": "lfo", "shape": "triangle", "rate": "10"},
                        "level": {
                            "kind": "affine",
                            "input": "wave",
                            "scale": 0.5,
                            "offset": 0.5,
                        },
                        "held": {"kind": "latch", "input": "level"},
                    },
                    "outputs": {"value": "held"},
                    "events": [
                        {
                            "source": "clock.pulse",
                            "target": "held",
                            "action": "capture",
                            "delay": "501/48000 s",
                        }
                    ],
                }
            },
            "bindings": [
                {
                    "kind": "envelfo",
                    "name": "hold",
                    "reference": "hold",
                    "output": "value",
                }
            ],
            "modulation": {
                "sources": [
                    {"name": "hold", "scope": "voice", "minimum": 0, "maximum": 1}
                ],
                "parameters": [
                    {
                        "target": target,
                        "scope": "voice",
                        "unit": "db",
                        "minimum": -12,
                        "maximum": 0,
                        "default": -12,
                    }
                ],
                "routes": [
                    {
                        "name": "amp",
                        "source": "hold",
                        "target": target,
                        "unit": "db",
                        "operation": "add",
                        "points": [
                            {"input": 0, "amount": 0},
                            {"input": 1, "amount": 12},
                        ],
                    }
                ],
            },
        }
    )
    end = 4501
    held = np.zeros(rate)
    for frame in range(651, end, 600):
        phase = frame / 4800
        held[frame:] = 2 * min(phase, 1 - phase)
    source = np.full((rate, 2), 0.2)
    source[end:] = 0
    expected = source * (10 ** ((-12 + 12 * held) / 20))[:, None]
    actions: list[audio_effects.EffectAction] = [
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main")
    ]
    # The first marker is queued at frame 150 and delivered at frame 651.
    replay_audio(tmp_path, graph, source, actions, expected, True, split=230)

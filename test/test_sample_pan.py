from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import change, onset
from test_sample_instrument import sample_score
from test_synth import check_audio
from ufor.instrument_trace import RetirementCause, VoiceRetirement
from ufor.samples import instrument, trace

from enge import live, sample_instrument


@pytest.mark.parametrize("law", ["native", "sfizz"])
@pytest.mark.parametrize("stereo", [False, True])
@pytest.mark.parametrize("position", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_pan_laws_render_absolute_gains_once(
    backend: Literal["numpy", "native"],
    tmp_path: Path,
    law: str,
    stereo: bool,
    position: float,
) -> None:
    document, audio = pan_score(law, stereo, position)
    prepared = sample_instrument.prepare(document, {"asset": audio})
    actions = trace.prepare(
        document.body, [onset(pitch=440).model_copy(update={"controls": {}})], seed=0
    ).actions
    renderer = sample_instrument.OfflineSampler(prepared, backend)
    first = renderer.advance(actions, 0, 24000)
    snapshot = renderer.snapshot()
    second = renderer.advance([], 24000, 48000)
    renderer.restore(snapshot)
    np.testing.assert_array_equal(renderer.advance([], 24000, 48000), second)
    gains = PAN_GAINS[law, stereo][[-1.0, -0.5, 0.0, 0.5, 1.0].index(position)]
    expected = (
        np.tile(([0.125, -0.0625] if stereo else [0.125, 0.125]), (48000, 1)) * gains
    )
    check_audio(tmp_path / "pan.wav", np.concatenate([first, second]), expected)


@pytest.mark.parametrize("law", ["native", "sfizz"])
@pytest.mark.parametrize("stereo", [False, True])
def test_persistent_and_native_live_pan_match_offline(
    tmp_path: Path, law: str, stereo: bool
) -> None:
    document, audio = pan_score(law, stereo, 0.5)
    prepared = sample_instrument.prepare(document, {"asset": audio})
    actions = trace.prepare(
        document.body, [onset(pitch=440).model_copy(update={"controls": {}})], seed=0
    ).actions
    expected = sample_instrument.OfflineSampler(prepared, "native").advance(
        actions, 0, 48000
    )
    persistent = sample_instrument.PersistentSampler(prepared, voices=2)
    check_audio(
        tmp_path / "persistent-pan.wav", persistent.advance(actions, 0, 48000), expected
    )
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared, voices=2)}, 997
    )
    output = np.empty_like(expected)
    for start in range(0, 48000, 997):
        end = min(start + 997, 48000)
        engine.advance_into(
            {"sample": [a for a in actions if start <= a.tick < end]},
            [],
            start,
            end,
            output[start:end],
        )
    check_audio(tmp_path / "native-live-pan.wav", output, expected)


def pan_score(
    law: str, stereo: bool, position: float
) -> tuple[instrument.SampleInstrumentScore, np.ndarray]:
    raw = sample_score(frames=48000).model_dump(mode="json")
    channels = ["left", "right"] if stereo else ["mono"]
    raw["assets"][0]["audio"]["channels"] = channels
    raw["body"]["pan_law"] = law
    parameter = "stereo_balance" if stereo else "pan"
    raw["body"]["settings"]["processing"] = {parameter: position / 2}
    raw["body"]["groups"] = [{"name": "pan", "processing": {parameter: position / 2}}]
    slot = raw["body"]["slots"][0]
    slot["group"] = "pan"
    slot.pop("processing")
    slot["channels"] = (
        [{"input": c, "output": c, "gain": 1} for c in channels]
        if stereo
        else [
            {"input": "mono", "output": c, "gain": 2**-0.5} for c in ["left", "right"]
        ]
    )
    audio = np.tile([0.125, -0.0625] if stereo else [0.125], (48000, 1))
    return instrument.SampleInstrumentScore.model_validate(raw), audio


@pytest.mark.parametrize("law", ["native", "sfizz"])
@pytest.mark.parametrize(
    ("stereo", "pair_start", "stereo_stages"),
    [
        (False, 0, False),
        (True, 0, False),
        (False, 2, False),
        (True, 2, False),
        (True, 0, True),
        (True, 2, True),
    ],
)
def test_sample_spatial_controls_compose_and_survive_snapshot_restore(
    tmp_path: Path, law: str, stereo: bool, pair_start: int, stereo_stages: bool
) -> None:
    document, source = pan_score(law, stereo, -0.5)
    raw = document.model_dump(mode="json")
    common = raw["body"]["settings"]
    common["controls"] = {"pan-wheel": {"default": 0}, "expression": {"default": 0.5}}
    slot = raw["body"]["slots"][0]
    if pair_start:
        raw["outputs"][0]["stream"]["channels"] = [
            "main-left",
            "main-right",
            "aux-left",
            "aux-right",
        ]
        slot["channels"] = [
            {"input": i, "output": o, "gain": 1 if stereo else 2**-0.5}
            for i, o in zip(
                ("left", "right") if stereo else ("mono", "mono"),
                ("aux-left", "aux-right"),
                strict=True,
            )
        ]
    for field in ("modulation", "bindings"):
        slot.pop(field, None)
    slot["crossfades"] = [
        {
            "input": "control",
            "control": "expression",
            "scope": "part",
            "start": 0,
            "end": 1,
            "direction": "in",
            "curve": "linear",
        }
    ]
    parameter = "stereo_balance" if stereo else "pan"
    target = {"name": "processing", "parameter": parameter}
    group = raw["body"]["groups"][0]
    for settings in (common, group):
        settings["modulation"] = {
            "sources": [
                {"name": "pan-wheel", "scope": "part", "minimum": 0, "maximum": 1}
            ],
            "parameters": [
                {
                    "target": target,
                    "unit": "normalized",
                    "scope": "voice",
                    "default": -0.25,
                    "minimum": -0.25,
                    "maximum": 0.5,
                }
            ],
            "routes": [
                {
                    "name": "pan-wheel",
                    "source": "pan-wheel",
                    "target": target,
                    "operation": "add",
                    "unit": "normalized",
                    "points": [{"input": 0, "amount": 0}, {"input": 1, "amount": 0.75}],
                }
            ],
        }
        settings["bindings"] = [
            {
                "name": "pan-wheel",
                "kind": "control",
                "control": "pan-wheel",
                "smoothing": "1/100",
            }
        ]
    if stereo_stages:
        common["processing"]["stereo_width"] = 0.75
        group["processing"].update(stereo_width=0.75, stereo_position=0.25)
        for field, initial, depth, smoothing in (
            ("stereo_width", 0.75, -1.5, "1/50"),
            ("stereo_position", 0.25, -1.25, "0"),
        ):
            target = {"name": "processing", "parameter": field}
            group["modulation"]["sources"].append(
                {"name": field, "scope": "part", "minimum": 0, "maximum": 1}
            )
            group["modulation"]["parameters"].append(
                {
                    "target": target,
                    "scope": "voice",
                    "unit": "normalized",
                    "minimum": initial + depth,
                    "maximum": initial,
                    "default": initial,
                }
            )
            group["modulation"]["routes"].append(
                {
                    "name": field,
                    "source": field,
                    "target": target,
                    "operation": "add",
                    "unit": "normalized",
                    "points": [
                        {"input": 0, "amount": 0},
                        {"input": 1, "amount": depth},
                    ],
                }
            )
            group["bindings"].append(
                {
                    "kind": "control",
                    "name": field,
                    "control": "pan-wheel",
                    "smoothing": smoothing,
                }
            )
    document = instrument.SampleInstrumentScore.model_validate(raw)
    prepared = sample_instrument.prepare(document, {"asset": source})
    actions = trace.prepare(
        document.body,
        [
            onset(pitch=440).model_copy(update={"controls": {}}),
            change(1000, 1, control="pan-wheel", scope="part"),
        ],
        seed=0,
    ).actions
    position = -0.5 + 1.5 * np.clip((np.arange(48000) - 1000) / 480, 0, 1)
    if stereo and law == "native":
        gains = np.column_stack(
            (1 - np.maximum(position, 0), 1 + np.minimum(position, 0))
        )
    else:
        angle = (position + 1) * (np.pi / 4)
        gains = np.column_stack((np.cos(angle), np.sin(angle)))
        if law == "sfizz":
            gains *= 10 ** (6 / 20) / 2**0.5 if stereo else 10 ** (3 / 20)
    expected = source * gains * 0.5
    if stereo_stages:
        frames = np.arange(48000)
        width = 0.5 - 1.5 * np.clip((frames - 1000) / 960, 0, 1)
        direct = np.sin((width + 1) * np.pi / 4)
        cross = np.cos((width + 1) * np.pi / 4)
        left, right = expected.T
        expected = np.column_stack(
            (left * direct + right * cross, left * cross + right * direct)
        )
        position = np.where(frames < 1000, 0.25, -1)
        if law == "native":
            expected *= np.column_stack(
                (1 - np.maximum(position, 0), 1 + np.minimum(position, 0))
            )
        else:
            angle = (position + 1) * np.pi / 4
            expected *= 2**0.5 * np.column_stack((np.cos(angle), np.sin(angle)))
    if pair_start:
        expected = np.column_stack((np.zeros_like(expected), expected))
    split, stop = 1201, 3203
    expected[stop:] = 0
    voice = next(a for a in actions if isinstance(a, trace.VoiceStart))
    tail_actions = [
        VoiceRetirement(
            tick=stop,
            ordinal=0,
            voice_id=voice.voice_id,
            action="stop",
            cause=RetirementCause.transport_stop,
        )
    ]
    for backend in ("numpy", "native"):
        renderer = sample_instrument.OfflineSampler(prepared, backend)
        first = renderer.advance(actions, 0, split)
        saved = renderer.snapshot()
        tail = renderer.advance(tail_actions, split, 48000)
        renderer.restore(saved)
        replay = np.concatenate(
            [
                renderer.advance([], split, 1700),
                renderer.advance(tail_actions, 1700, 48000),
            ]
        )
        np.testing.assert_array_equal(tail, replay)
        check_audio(
            tmp_path / f"{backend}-spatial.wav", np.concatenate([first, tail]), expected
        )
    engine = live.NativeLiveEngine(
        {"sample": sample_instrument.PersistentSampler(prepared, voices=2)}, 48000
    )
    output = np.empty_like(expected)
    engine.advance_into({"sample": actions}, [], 0, split, output[:split])
    live_saved = engine.snapshot()
    engine.advance_into({"sample": tail_actions}, [], split, 48000, output[split:])
    check_audio(tmp_path / "live-spatial.wav", output, expected)
    engine.restore(live_saved)
    replay_end = stop + 997
    live_replay = np.empty_like(output[split:replay_end])
    for start in range(split, replay_end, 997):
        end = min(start + 997, replay_end)
        engine.advance_into(
            {"sample": [a for a in tail_actions if start <= a.tick < end]},
            [],
            start,
            end,
            live_replay[start - split : end - split],
        )
    np.testing.assert_array_equal(output[split:replay_end], live_replay)


PAN_GAINS = {
    ("native", False): [
        [1, 0],
        [0.9238795325112867, 0.3826834323650898],
        [2**-0.5, 2**-0.5],
        [0.3826834323650898, 0.9238795325112867],
        [0, 1],
    ],
    ("native", True): [[1, 0], [1, 0.5], [1, 1], [0.5, 1], [0, 1]],
    ("sfizz", False): [
        [1.4125375446227544, 0],
        [1.3050145263807111, 0.5405547159207919],
        [0.9988148764833452, 0.9988148764833452],
        [0.5405547159207919, 1.3050145263807111],
        [0, 1.4125375446227544],
    ],
    ("sfizz", True): [
        [1.4108635131604637, 0],
        [1.3034679229759207, 0.5399140918149152],
        [0.9976311574844398, 0.9976311574844398],
        [0.5399140918149152, 1.3034679229759207],
        [0, 1.4108635131604637],
    ],
}

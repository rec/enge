from fractions import Fraction
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_effects import graph_input
from test_noise import score, trigger
from test_sample_pan import pan_score
from test_synth import check_audio
from ufor import audio_effects, instrument_trace
from ufor.envelfo import LFO, Envelope
from ufor.events import ControlChange, Release
from ufor.morphing import ControlTarget, InsertTarget, Morph
from ufor.samples import instrument, processing, trace
from ufor.segments import Segment

from enge import effects, live, noise, sample_instrument, synth
from enge.morphing import (
    ScenePlayer,
    SceneSnapshot,
    capture_scene,
    generator_positions,
    print_lanes,
    record_positions,
)


def pedal() -> Morph:
    return Morph(
        owner="wind",
        control="pedal",
        targets=[
            ControlTarget(name="brightness", scope="trigger", control="color"),
            InsertTarget(
                name="level", processor="trim", parameter="gain_db", unit="db"
            ),
        ],
        scenes=[{"brightness": 0, "level": 0}, {"brightness": 1, "level": -12}],
    )


def move(tick: int, value: float) -> ControlChange:
    return ControlChange(
        tick=tick, ordinal=0, control="pedal", scope="instrument", value=value
    )


def trim() -> effects.PreparedEffects:
    return effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.instrument,
            graph_input(),
            [audio_effects.Gain(name="trim", gain_db=-3)],
            48000,
            owner="wind",
        ),
        48000,
    )


def test_pedal_follows_both_notes_without_retriggering(tmp_path: Path) -> None:
    document = score()
    definition = noise.prepare(document)
    graph = trim()
    morph = pedal()
    notes = synth.prepare_trace(
        document,
        [
            trigger(),
            trigger(3000, "second"),
            Release(tick=6000, ordinal=0, part="main", trigger_id="note"),
            Release(tick=13500, ordinal=0, part="main", trigger_id="second"),
        ],
        seed=9,
    )
    positions = record_positions(
        morph,
        [
            trigger(),
            move(0, 0),
            move(2400, 0.5),
            move(4000, 1),
            move(7200, 0.5),
            move(9600, 0),
            move(12000, 1),
        ],
    )
    direct = synth.prepare_trace(
        document,
        [
            trigger(),
            ControlChange(
                tick=2400,
                ordinal=0,
                control="color",
                scope="trigger",
                part="main",
                trigger_id="note",
                value=0.5,
            ),
            trigger(3000, "second").model_copy(update={"controls": {"color": 0.5}}),
            *[
                ControlChange(
                    tick=4000,
                    ordinal=i,
                    control="color",
                    scope="trigger",
                    part="main",
                    trigger_id=n,
                    value=1,
                )
                for i, n in enumerate(("note", "second"))
            ],
            Release(tick=6000, ordinal=0, part="main", trigger_id="note"),
            *[
                ControlChange(
                    tick=p.tick,
                    ordinal=0,
                    control="color",
                    scope="trigger",
                    part="main",
                    trigger_id="second",
                    value=p.value,
                )
                for p in positions[3:]
            ],
            Release(tick=13500, ordinal=0, part="main", trigger_id="second"),
        ],
        seed=9,
    )
    expected = noise.OfflineNoise(definition).advance(list(direct.actions), 0, 48000)
    for p, q in zip(positions, [*positions[1:], move(48000, 0)], strict=True):
        expected[p.tick : q.tick] *= 10 ** (-12 * p.value / 20)
    assert np.any(expected[6500:7000])
    for backend in ("numpy", "native", "live"):

        def owner(
            size: int, backend: str = backend
        ) -> live.LiveEngine | live.NativeLiveEngine:
            if backend == "live":
                return live.NativeLiveEngine(
                    {"wind": noise.PersistentNoise(definition, voices=4)},
                    size,
                    instrument_effects={"wind": graph},
                )
            engine_backend: Literal["native", "numpy"] = (
                "native" if backend == "native" else "numpy"
            )
            return live.LiveEngine(
                {"wind": noise.OfflineNoise(definition, engine_backend)},
                instrument_effects={"wind": graph},
                backend=engine_backend,
            )

        player = ScenePlayer(morph, {"wind": document}, {"wind": graph})
        engine = owner(127)
        actual = np.empty_like(expected)
        start = 0
        for boundary, size in [(6500, 127), (48000, 512)]:
            if start:
                state = SceneSnapshot.model_validate_json(
                    player.snapshot().model_dump_json()
                )
                player = ScenePlayer(morph, {"wind": document}, {"wind": graph})
                player.restore(state)
                if isinstance(engine, live.NativeLiveEngine):
                    native_state = engine.snapshot()
                    engine.close()
                    engine = owner(size)
                    assert isinstance(engine, live.NativeLiveEngine)
                    engine.restore(native_state)
                else:
                    saved = engine.snapshot()
                    engine = owner(size)
                    assert isinstance(engine, live.LiveEngine)
                    engine.restore(saved)
            while start < boundary:
                end = min(start + size, boundary)
                batch, insert = player.advance(
                    [a for a in notes.actions if start <= a.tick < end],
                    [p for p in positions if start <= p.tick < end],
                    start,
                    end,
                )
                engine.advance_into(
                    {"wind": batch},
                    [],
                    start,
                    end,
                    actual[start:end],
                    instrument_effect_actions={"wind": insert},
                )
                start = end
        check_audio(tmp_path / f"wind-{backend}.wav", actual, expected)


def test_generator_take_and_editable_lanes() -> None:
    definition = pedal()
    envelope = Envelope(segments=[Segment(duration=Fraction(1, 100), to=1)])
    positions = generator_positions("pedal", envelope, 48000, 0, 481)
    lanes = print_lanes(definition, positions)
    assert lanes["level"][240] == (240, -6)
    assert lanes["brightness"][-1] == (480, 1)
    changed = definition.model_copy(deep=True)
    changed.scenes[1]["level"] = -24
    assert print_lanes(changed, positions)["level"][240] == (240, -12)
    lfo = LFO(rate=Fraction(100), center=0.5, depth=0.5)
    take = generator_positions("pedal", lfo, 48000, 0, 481)
    assert take == generator_positions(
        "pedal", lfo, 48000, 0, 127
    ) + generator_positions("pedal", lfo, 48000, 127, 481)
    assert take[120].value == pytest.approx(1)


def test_capture_and_reverse_in_destination_units() -> None:
    graph = effects.prepare(
        effects.serial_graph(
            audio_effects.AttachmentScope.instrument,
            graph_input(),
            [
                audio_effects.Gain(name="trim", gain_db=-12),
                audio_effects.ModalBank(
                    name="body",
                    bank=processing.ModalBankSettings(
                        modes=[
                            processing.ModalMode(
                                frequency_hz=440, gain=1, decay_seconds=1
                            )
                        ]
                    ),
                ),
                audio_effects.Filter(
                    name="tone",
                    filters=[
                        processing.ResonantFilter(
                            name="band", response="lowpass", cutoff_hz=200
                        )
                    ],
                ),
            ],
            48000,
            owner="wind",
        ),
        48000,
    )
    targets = [
        *pedal().targets,
        InsertTarget(
            name="pitch", processor="body", parameter="transpose_cents", unit="cents"
        ),
        InsertTarget(
            name="cutoff",
            processor="tone",
            parameter="band-cutoff_hz",
            unit="hz",
            rule="log",
        ),
    ]
    first = capture_scene(targets, score(), graph)
    assert first == dict(brightness=0, level=-12, pitch=0, cutoff=200)
    morph = Morph(
        owner="wind",
        control="pedal",
        targets=targets,
        scenes=[first, dict(brightness=1, level=0, pitch=1200, cutoff=3200)],
    )
    player = ScenePlayer(morph, {"wind": score()}, {"wind": graph})
    take = [move(i, x) for i, x in enumerate([0, 0.5, 1, 0.5] * 10)]
    _, inserts = player.advance([], take, 0, len(take))
    assert [
        a.value for a in inserts if isinstance(a, audio_effects.ParameterAction)
    ] == pytest.approx([-12, 0, 200, -6, 600, 800, 0, 1200, 3200, -6, 600, 800] * 10)


def test_pad_edges_pan_and_fade_mono_audio(tmp_path: Path) -> None:
    original, audio = pan_score("native", False, 0)
    raw = original.model_dump(mode="json")
    common = raw["body"]["settings"]
    common["controls"] = {
        "position": {"polarity": "bipolar"},
        "level": {"default": 1},
        "unused": {"default": 0.25},
    }
    for field in ("bindings", "modulation", "crossfades"):
        raw["body"]["slots"][0].pop(field, None)
    routes = dict(sources=[], parameters=[], routes=[])
    common["bindings"] = []
    for name, scope, parameter, unit, low, default, operation in [
        ("position", "part", "pan", "normalized", -1, 0, "add"),
        ("level", "instrument", "amplitude", "ratio", 0, 1, "multiply"),
    ]:
        target = dict(name="processing", parameter=parameter)
        routes["sources"].append(dict(name=name, scope=scope, minimum=low, maximum=1))
        routes["parameters"].append(
            dict(
                target=target,
                unit=unit,
                scope="voice",
                minimum=low,
                maximum=1,
                default=default,
            )
        )
        routes["routes"].append(
            dict(
                name=name,
                source=name,
                target=target,
                unit=unit,
                operation=operation,
                points=[dict(input=low, amount=low), dict(input=1, amount=1)],
            )
        )
        common["bindings"].append(
            dict(kind="control", name=name, control=name, smoothing=0)
        )
    common["modulation"] = routes
    document = instrument.SampleInstrumentScore.model_validate(raw)
    scenes = [dict(pan=p, fade=f) for f in (1, 0) for p in (-1, 1)]
    pad = Morph(
        owner="sample",
        control="pedal",
        y_control="y",
        targets=[
            ControlTarget(
                name="pan", control="position", scope="part", rule="equal_power"
            ),
            ControlTarget(
                name="fade", control="level", scope="instrument", rule="mute"
            ),
        ],
        scenes=scenes,
    )
    take = []
    expected = np.zeros((48000, 2))
    for a, b in [(0, 1), (1, 3), (3, 2), (2, 0)]:
        edge = Morph(
            owner="sample",
            control="pedal",
            targets=pad.targets,
            scenes=[scenes[a], scenes[b]],
        )
        for t in (0, 0.25, 0.5, 0.75, 1):
            frame = len(take) * 1200
            x = (1 - t) * (a % 2) + t * (b % 2)
            y = (1 - t) * (a // 2) + t * (b // 2)
            take.extend(
                [
                    move(frame, x),
                    move(frame, y).model_copy(update={"ordinal": 1, "control": "y"}),
                ]
            )
            point = edge.values(t)
            angle = (point["pan"] + 1) * np.pi / 4
            expected[frame : frame + 2400] = (
                0.125 * point["fade"] * np.array([np.cos(angle), np.sin(angle)])
            )
    actions = trace.prepare(
        document.body, [onset(pitch=440).model_copy(update={"controls": {}})], seed=0
    ).actions
    raw["body"]["pan_law"] = "sfizz"
    with pytest.raises(ValueError, match="native mono pan"):
        ScenePlayer(
            pad, {"sample": instrument.SampleInstrumentScore.model_validate(raw)}
        )
    batch, _ = ScenePlayer(pad, {"sample": document}).advance(actions, take, 0, 48000)
    context = next(a for a in batch if isinstance(a, instrument_trace.TriggerContext))
    assert context.controls["unused"] == 0.25
    prepared = sample_instrument.prepare(document, {"asset": audio})
    actual = sample_instrument.OfflineSampler(prepared, "native").advance(
        batch, 0, 48000
    )
    check_audio(tmp_path / "pad.wav", actual, expected)


def test_prepare_and_block_failures_do_not_change_the_player() -> None:
    graph = trim()
    scene = pedal()
    player = ScenePlayer(scene, {"wind": score()}, {"wind": graph})
    before = player.snapshot()
    with pytest.raises(ValueError, match="Conflicting"):
        player.advance(
            [],
            [],
            0,
            1,
            insert_actions=[
                audio_effects.ParameterAction(
                    tick=0, ordinal=0, processor="trim", parameter="gain_db", value=-2
                )
            ],
        )
    with pytest.raises(ValueError, match="Conflicting"):
        player.advance(
            [
                instrument_trace.ControlObservation(
                    tick=0,
                    ordinal=0,
                    scope="trigger",
                    control="color",
                    value=1,
                    part="main",
                    trigger_id="a",
                )
            ],
            [],
            0,
            1,
        )
    assert player.snapshot() == before
    with pytest.raises(ValueError, match="Unknown scene owner"):
        ScenePlayer(scene, {"other": score()})
    with pytest.raises(ValueError, match="Missing instrument insert"):
        ScenePlayer(scene, {"wind": score()})
    invalid = scene.model_dump()
    invalid["targets"][1]["unit"] = "cents"
    with pytest.raises(ValueError, match="Incompatible unit"):
        ScenePlayer(Morph.model_validate(invalid), {"wind": score()}, {"wind": graph})
    invalid["targets"][0]["scope"] = "part"
    with pytest.raises(ValueError, match="Missing part binding"):
        ScenePlayer(Morph.model_validate(invalid), {"wind": score()}, {"wind": graph})

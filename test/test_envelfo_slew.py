from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_envelfo_threshold import threshold_score
from test_lfo_instrument import lfo_score
from test_synth import check_audio
from ufor import instrument_trace, synth_trace
from ufor.control import TempoMap
from ufor.synth import SynthInstrumentScore

from enge import synth


def slew_score(
    rise: float,
    fall: float,
    initial: float | None,
    clock: str = "seconds",
    *,
    rate: str = "2",
) -> SynthInstrumentScore:
    raw = lfo_score("synth").model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"] = {
        "gesture": {
            "kind": "patch",
            "envelfos": {
                "clock": {
                    "kind": "lfo",
                    "shape": "square",
                    "rate": rate,
                    "phase": "1/2",
                },
                "smooth": {
                    "kind": "slew",
                    "input": "clock",
                    "rise": rise,
                    "fall": fall,
                    "initial": initial,
                },
                "shared": {"kind": "sum", "inputs": ["smooth", "smooth"]},
                "level": {
                    "kind": "affine",
                    "input": "shared",
                    "scale": 0.25,
                    "offset": 0.5,
                },
            },
            "outputs": {"value": "level"},
            "clock": clock,
        }
    }
    voice["bindings"][0].update(reference="gesture", output="value")
    maximum = 0.5 + 0.5 * max(1.0, 1.0 if initial is None else initial)
    voice["modulation"]["sources"][0].update(minimum=0, maximum=maximum)
    voice["modulation"]["parameters"][0]["maximum"] = maximum
    voice["modulation"]["routes"][0]["points"] = [
        {"input": 0, "amount": 0},
        {"input": maximum, "amount": maximum},
    ]
    return SynthInstrumentScore.model_validate(raw)


@pytest.mark.parametrize(
    "rise,fall,initial,clock",
    [
        (80.0, 40.0, None, "seconds"),
        (80.0, 40.0, 0.5, "seconds"),
        (0.0, 0.0, 0.5, "seconds"),
        (0.0, 40.0, 0.5, "seconds"),
        (80.0, 0.0, None, "seconds"),
        (100000.0, 100000.0, None, "seconds"),
        (80.0, 40.0, 1.5, "seconds"),
        (20.0, 40.0, None, "beats"),
    ],
)
def test_slew_shared_state_limits_rates_and_restores_mid_ramp(
    tmp_path: Path,
    rise: float,
    fall: float,
    initial: float | None,
    clock: str,
    envelfo_baseline: Callable[[int], np.ndarray],
) -> None:
    rise *= 4
    fall *= 4
    document = slew_score(
        rise, fall, initial, clock, rate="2" if clock == "beats" else "80"
    )
    events = [onset(0, pitch=0.1).model_copy(update={"controls": {}})]
    actions = synth_trace.prepare(document.body, events, seed=5).actions
    tempo = (
        TempoMap.model_validate(
            {
                "points": [
                    {"at_seconds": "0", "beat": "0", "bpm": "4800"},
                    {
                        "at_seconds": "1/320",
                        "beat": "1/4",
                        "bpm": "4800",
                        "running": False,
                    },
                ]
            }
        )
        if clock == "beats"
        else None
    )
    active_end = 1200
    inputs = (
        np.where(np.arange(active_end) >= 150, 1.0, -1.0)
        if clock == "beats"
        else np.tile(np.repeat([-1.0, 1.0], 300), 2)
    )
    values = np.empty(active_end)
    values[0] = inputs[0] if initial is None else initial
    for i in range(1, active_end):
        previous = values[i - 1]
        values[i] = (
            min(inputs[i], previous + rise / 48000)
            if inputs[i] >= previous
            else max(inputs[i], previous - fall / 48000)
        )
    if clock == "beats":
        assert values[600] > values[300]
    baseline = envelfo_baseline(0)
    expected = np.zeros_like(baseline)
    expected[:active_end] = baseline[:active_end] * (0.5 + 0.5 * values)[:, None]
    voice = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    retirement = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice.voice_id,
        action="stop",
        cause="transport_stop",
    )
    definition = synth.prepare(document)
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(definition, voices=1, tempo_map=tempo)
            if backend == "persistent"
            else synth.OfflineSynth(definition, backend, tempo_map=tempo)
        )
        split, replay_end = 351, 433
        first = renderer.advance(actions, 0, split)
        snapshot = renderer.snapshot()
        middle = renderer.advance([], split, replay_end)
        renderer.restore(snapshot)
        np.testing.assert_array_equal(renderer.advance([], split, replay_end), middle)
        tail = renderer.advance([], replay_end, active_end)
        silence = renderer.advance([retirement], active_end, 48000)
        check_audio(
            tmp_path / f"slew-{clock}-{rise}-{fall}-{initial}-{backend}.wav",
            np.vstack((first, middle, tail, silence)),
            expected,
        )


def test_slew_initializes_fresh_when_a_voice_slot_is_reused(tmp_path: Path) -> None:
    document = slew_score(80, 40, 0.5, rate="20")
    events = [
        onset(t, trigger_id=n, pitch=0.1).model_copy(update={"controls": {}})
        for t, n in ((0, "first"), (3000, "second"))
    ]
    actions = synth_trace.prepare(document.body, events, seed=5).actions
    first, second = [a for a in actions if isinstance(a, instrument_trace.VoiceStart)]
    stop = instrument_trace.VoiceRetirement(
        tick=1600,
        ordinal=0,
        voice_id=first.voice_id,
        action="stop",
        cause="transport_stop",
    )
    actions.insert(next(i for i, a in enumerate(actions) if a.tick >= 3000), stop)
    actions.append(stop.model_copy(update={"tick": 4800, "voice_id": second.voice_id}))
    definition = synth.prepare(document)
    reference = synth.OfflineSynth(definition).advance(actions, 0, 48000)
    assert reference[3000, 0] == pytest.approx(0.75)
    native = synth.PersistentSynth(definition, voices=1)
    before = native.advance([a for a in actions if a.tick < 1600], 0, 1600)
    snapshot = native.snapshot()
    tail = native.advance([a for a in actions if a.tick >= 1600], 1600, 48000)
    native.restore(snapshot)
    np.testing.assert_array_equal(
        native.advance([a for a in actions if a.tick >= 1600], 1600, 48000), tail
    )
    check_audio(tmp_path / "slew-reuse.wav", np.vstack((before, tail)), reference)


def test_slew_drives_threshold_cues_on_the_following_frame(
    tmp_path: Path, envelfo_baseline: Callable[[int], np.ndarray]
) -> None:
    raw = threshold_score("cue").model_dump(mode="json")
    children = raw["body"]["voices"][0]["envelfos"]["gesture"]["envelfos"]
    children["clock"]["rate"] = "40"
    children["smooth"] = {"kind": "slew", "input": "clock", "rise": 160, "fall": 120}
    children["edge"].update(input="smooth", lower=-0.3113, upper=0.2313)
    document = SynthInstrumentScore.model_validate(raw)
    events = [onset(0, pitch=0.1).model_copy(update={"controls": {}})]
    actions = synth_trace.prepare(document.body, events, seed=5).actions
    active_end = 4800
    voice = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    retirement = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice.voice_id,
        action="stop",
        cause="transport_stop",
    )
    levels = np.empty(active_end)
    smooth = -1.0
    high = False
    for i, value in enumerate(np.tile(np.repeat([-1.0, 1.0], 600), 4)):
        levels[i] = 1.0 if high else 0.75
        if i:
            smooth = (
                min(value, smooth + 160 / 48000)
                if value >= smooth
                else max(value, smooth - 120 / 48000)
            )
        if not high and smooth >= 0.2313:
            high = True
        elif high and smooth <= -0.3113:
            high = False
    baseline = envelfo_baseline(0)
    expected = np.zeros_like(baseline)
    expected[:active_end] = baseline[:active_end] * levels[:, None]
    edges = np.diff(levels)
    assert np.count_nonzero(edges > 0) == 4
    assert np.count_nonzero(edges < 0) == 3
    # Stop after detection, before the following frame delivers its stage cue.
    split = int(np.flatnonzero(edges > 0)[0] + 1)
    definition = synth.prepare(document)
    for backend in ("numpy", "native", "persistent"):
        renderer = (
            synth.PersistentSynth(definition, voices=1)
            if backend == "persistent"
            else synth.OfflineSynth(definition, backend)
        )
        before = renderer.advance(actions, 0, split)
        snapshot = renderer.snapshot()
        tail = renderer.advance([], split, active_end)
        renderer.restore(snapshot)
        np.testing.assert_array_equal(renderer.advance([], split, active_end), tail)
        silence = renderer.advance([retirement], active_end, 48000)
        check_audio(
            tmp_path / f"slew-threshold-{backend}.wav",
            np.vstack((before, tail, silence)),
            expected,
        )

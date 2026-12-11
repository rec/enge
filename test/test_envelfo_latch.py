from collections.abc import Callable
from math import ceil
from pathlib import Path

import numpy as np
import pytest
from envelfo.random import random_word
from test_dynamic_synth import onset
from test_envelfo_sample_hold import sample_hold_score
from test_synth import check_audio
from ufor import envelfo_random, instrument_trace, synth_trace
from ufor.synth import SynthInstrumentScore

from enge import synth


def latch_score(
    source_kind: str, probability: float, rate_scale: int = 1
) -> SynthInstrumentScore:
    raw = sample_hold_score(
        "stages" if source_kind == "stages" else "lfo",
        probability,
        rate_scale=rate_scale,
    ).model_dump(mode="json")
    patch = raw["body"]["voices"][0]["envelfos"]["gesture"]
    patch["envelfos"].update(
        {
            "wave": {"kind": "lfo", "shape": "triangle", "rate": str(2 * rate_scale)},
            "pressure": {
                "kind": "affine",
                "input": "wave",
                "scale": 0.5,
                "offset": 0.5,
            },
            "left": {"kind": "latch", "input": "pressure"},
            "right": {"kind": "latch", "input": "pressure"},
        }
    )
    patch["envelfos"].pop("product")
    patch["envelfos"]["sum"] = {"kind": "sum", "inputs": ["left", "right"]}
    patch["envelfos"]["level"].update(input="sum", scale=0.25)
    # A fractional-frame delay distinguishes emission, delivery, and observation.
    patch["events"][0]["delay"] = f"{12000 // rate_scale + 1}/192000"
    for connection in patch["events"]:
        connection["action"] = "capture"
    if source_kind == "threshold":
        patch["envelfos"]["clock"].update(shape="square", phase="1/2")
        patch["envelfos"]["edge"] = {
            "kind": "threshold",
            "input": "clock",
            "lower": -0.25,
            "upper": 0.25,
        }
        for connection in patch["events"]:
            connection["source"] = "edge.rising"
    return SynthInstrumentScore.model_validate(raw)


@pytest.mark.parametrize(
    "backend,source_kind,probability",
    [
        *(
            ("native", k, p)
            for k in ("lfo", "stages", "threshold")
            for p in (0.0, 0.5, 1.0)
        ),
        ("numpy", "lfo", 0.0),
        ("numpy", "stages", 0.5),
        ("numpy", "threshold", 1.0),
        ("persistent", "lfo", 0.5),
        ("persistent", "stages", 1.0),
        ("persistent", "threshold", 0.0),
    ],
)
def test_latch_captures_delivery_frame_with_independent_gates_and_snapshot(
    tmp_path: Path,
    backend: str,
    source_kind: str,
    probability: float,
    envelfo_baseline: Callable[[int], np.ndarray],
) -> None:
    document = latch_score(source_kind, probability, rate_scale=30)
    events = [onset(0, pitch=0.1).model_copy(update={"controls": {}})]
    actions = synth_trace.prepare(document.body, events, seed=81).actions
    start = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    stop = 1600
    phase = (np.arange(stop) % 800) / 800
    input_values = np.where(phase < 0.5, 2 * phase, 2 - 2 * phase)
    held_values: list[np.ndarray] = []
    for order, child in enumerate(("left", "right")):
        held = np.full(stop, input_values[0])
        state = start.envelfo_key ^ envelfo_random.stream_key(
            0, f"gesture:capture-{child}-{order}"
        )
        every, offset, delay = (2, 1, 100.25) if order == 0 else (3, 0, 50)
        cutoff = int((probability if order == 0 else 1) * 2**53)
        first = 100 if source_kind == "threshold" else 50
        for i, at in enumerate(range(first, stop, 200)):
            if i < offset or (i - offset) % every or cutoff == 0:
                continue
            if cutoff != 2**53:
                state, word = random_word(state)
                if word >> 11 >= cutoff:
                    continue
            frame = ceil(at + delay + (1 if source_kind == "threshold" else 0))
            if frame < stop:
                held[frame:] = input_values[frame]
        held_values.append(held)
    signal = 0.5 + 0.25 * (held_values[0] + held_values[1])
    expected = np.zeros_like(envelfo_baseline(0))
    expected[:stop] = envelfo_baseline(0)[:stop] * signal[:, None]
    definition = synth.prepare(document)
    renderer = (
        synth.PersistentSynth(definition, voices=1)
        if backend == "persistent"
        else synth.OfflineSynth(definition, backend)
    )
    # Snapshot after emission, with delayed captures still queued.
    split, replay_end = 301, 435
    first_audio = renderer.advance(actions, 0, split)
    snapshot = renderer.snapshot()
    middle = renderer.advance([], split, replay_end)
    renderer.restore(snapshot)
    np.testing.assert_array_equal(renderer.advance([], split, replay_end), middle)
    retire = instrument_trace.VoiceRetirement(
        tick=stop,
        ordinal=0,
        voice_id=start.voice_id,
        cause=instrument_trace.RetirementCause.transport_stop,
        action="stop",
    )
    tail = renderer.advance([retire], replay_end, 48000)
    check_audio(
        tmp_path / f"latch-{source_kind}-{probability}-{backend}.wav",
        np.vstack((first_audio, middle, tail)),
        expected,
    )


@pytest.mark.parametrize("backend", ["numpy", "native", "persistent"])
@pytest.mark.parametrize("mode", ["unconnected", "connected", "slew"])
def test_latch_activation_and_same_frame_captures(
    tmp_path: Path,
    backend: str,
    mode: str,
    envelfo_baseline: Callable[[int], np.ndarray],
) -> None:
    raw = latch_score("lfo", 1, rate_scale=10).model_dump(mode="json")
    patch = raw["body"]["voices"][0]["envelfos"]["gesture"]
    if mode != "unconnected":
        for connection in patch["events"]:
            connection.update(every=1, offset=0, delay="0")
        # Repeated commands at one timestamp must not advance the input twice.
        patch["events"].append(dict(patch["events"][0]))
    else:
        patch["events"] = []
    if mode == "slew":
        patch["envelfos"]["smooth"] = {
            "kind": "slew",
            "input": "wave",
            "rise": 20,
            "fall": 40,
        }
        patch["envelfos"]["pressure"]["input"] = "smooth"
    document = SynthInstrumentScore.model_validate(raw)
    events = [onset(0, pitch=0.1).model_copy(update={"controls": {}})]
    actions = synth_trace.prepare(document.body, events, seed=0).actions
    active_end = 4800
    phase = (np.arange(active_end) % 2400) / 2400
    inputs = np.where(phase < 0.5, 2 * phase, 2 - 2 * phase)
    if mode == "slew":
        wave = 2 * inputs - 1
        smooth = np.empty(active_end)
        smooth[0] = wave[0]
        for i in range(1, active_end):
            smooth[i] = (
                min(wave[i], smooth[i - 1] + 20 / 48000)
                if wave[i] >= smooth[i - 1]
                else max(wave[i], smooth[i - 1] - 40 / 48000)
            )
        inputs = 0.5 + 0.5 * smooth
    held = np.full(active_end, inputs[0])
    if mode != "unconnected":
        for frame in range(150, active_end, 600):
            held[frame:] = inputs[frame]
    baseline = envelfo_baseline(0)
    expected = np.zeros_like(baseline)
    expected[:active_end] = baseline[:active_end] * (0.5 + 0.5 * held)[:, None]
    voice = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    stop = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=voice.voice_id,
        cause="transport_stop",
        action="stop",
    )
    definition = synth.prepare(document)
    renderer = (
        synth.PersistentSynth(definition, voices=1)
        if backend == "persistent"
        else synth.OfflineSynth(definition, backend)
    )
    check_audio(
        tmp_path / f"latch-activation-{mode}-{backend}.wav",
        renderer.advance([*actions, stop], 0, 48000),
        expected,
    )


def test_latch_discards_pending_captures_and_initializes_reused_voice_slot(
    tmp_path: Path,
) -> None:
    raw = latch_score("lfo", 1, rate_scale=10).model_dump(mode="json")
    patch = raw["body"]["voices"][0]["envelfos"]["gesture"]
    patch["envelfos"]["wave"]["phase"] = "1/4"
    for connection in patch["events"]:
        connection.update(every=1, offset=0, delay="1/80")
    document = SynthInstrumentScore.model_validate(raw)
    reuse_at, stop_at = 1600, 3600
    events = [
        onset(t, trigger_id=n, pitch=0.1).model_copy(update={"controls": {}})
        for t, n in ((0, "first"), (reuse_at, "second"))
    ]
    actions = synth_trace.prepare(document.body, events, seed=0).actions
    first, second = [a for a in actions if isinstance(a, instrument_trace.VoiceStart)]
    stop = instrument_trace.VoiceRetirement(
        tick=reuse_at,
        ordinal=0,
        voice_id=first.voice_id,
        action="stop",
        cause="transport_stop",
    )
    actions.insert(next(i for i, a in enumerate(actions) if a.tick >= reuse_at), stop)
    actions.append(
        instrument_trace.VoiceRetirement(
            tick=stop_at,
            ordinal=0,
            voice_id=second.voice_id,
            action="stop",
            cause="transport_stop",
        )
    )
    definition = synth.prepare(document)
    reference = synth.OfflineSynth(definition).advance(actions, 0, 48000)
    assert reference[reuse_at, 0] == pytest.approx(0.75)
    assert reference[1950, 0] == pytest.approx(0.75)
    assert reference[2350, 0] != pytest.approx(0.75)
    native = synth.PersistentSynth(definition, voices=1)
    before = native.advance([a for a in actions if a.tick < reuse_at], 0, reuse_at)
    snapshot = native.snapshot()
    tail_actions = [a for a in actions if a.tick >= reuse_at]
    tail = native.advance(tail_actions, reuse_at, 48000)
    native.restore(snapshot)
    np.testing.assert_array_equal(native.advance(tail_actions, reuse_at, 48000), tail)
    check_audio(
        tmp_path / "latch-voice-reuse.wav", np.vstack((before, tail)), reference
    )

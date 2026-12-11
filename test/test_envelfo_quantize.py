from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from test_dynamic_synth import onset
from test_lfo_instrument import lfo_score
from test_synth import check_audio
from ufor import instrument_trace, synth_trace
from ufor.synth import SynthInstrumentScore

from enge import synth


@pytest.mark.parametrize("backend", ["numpy", "native", "persistent"])
@pytest.mark.parametrize("scope", ["voice", "part", "instrument"])
@pytest.mark.parametrize(
    "step,origin,output",
    [(0.5, 0.0, "steps"), (0.75, 0.125, "level"), (1.5, 0.0, "level")],
)
def test_quantize_grid_matches_across_clocks_partitions_and_snapshots(
    tmp_path: Path,
    backend: str,
    scope: str,
    step: float,
    origin: float,
    output: str,
    envelfo_baseline: Callable[[int], np.ndarray],
) -> None:
    raw = lfo_score("synth", scope).model_dump(mode="json")
    voice = raw["body"]["voices"][0]
    voice["envelfos"]["envelfo"] = {
        "kind": "patch",
        "scope": scope,
        "envelfos": {
            "wave": {"kind": "lfo", "shape": "triangle", "rate": "8"},
            "steps": {
                "kind": "quantize",
                "input": "wave",
                "step": step,
                "origin": origin,
            },
            "shared": {"kind": "sum", "inputs": ["steps", "steps"]},
            "level": {
                "kind": "affine",
                "input": "shared",
                "scale": 0.125,
                "offset": 0.5,
            },
        },
        "outputs": {"value": output},
    }
    voice["bindings"][0]["output"] = "value"
    minimum, maximum = (-2, 2) if output == "steps" else (0, 1)
    voice["modulation"]["sources"][0].update(minimum=minimum, maximum=maximum)
    voice["modulation"]["parameters"][0]["maximum"] = 1
    voice["modulation"]["routes"][0]["points"] = [
        {"input": minimum, "amount": 0},
        {"input": maximum, "amount": 1},
    ]
    document = SynthInstrumentScore.model_validate(raw)
    note_at, split, replay_end, active_end = 1500, 3251, 4329, 12000
    events = [onset(note_at, pitch=0.1).model_copy(update={"controls": {}})]
    actions = synth_trace.prepare(document.body, events, seed=5).actions
    started = next(a for a in actions if isinstance(a, instrument_trace.VoiceStart))
    stop = instrument_trace.VoiceRetirement(
        tick=active_end,
        ordinal=0,
        voice_id=started.voice_id,
        action="stop",
        cause="transport_stop",
    )
    plain = envelfo_baseline(note_at)
    frames = np.arange(active_end) - (note_at if scope == "voice" else 0)
    phase = (frames % 6000) / 6000
    values = np.where(phase < 0.5, 4 * phase - 1, 3 - 4 * phase)
    grid = origin + step * np.arange(-4, 5)
    boundaries = (grid[:-1] + grid[1:]) / 2
    quantized = grid[np.searchsorted(boundaries, values, side="right")]
    if step == 1.5:
        assert quantized.max() > 1
        assert quantized.min() < -1
    expected = np.zeros_like(plain)
    expected[:active_end] = plain[:active_end] * (0.5 + 0.25 * quantized)[:, None]
    definition = synth.prepare(document)
    renderer = (
        synth.PersistentSynth(definition, voices=1)
        if backend == "persistent"
        else synth.OfflineSynth(definition, backend)
    )
    whole = renderer.advance([*actions, stop], 0, 48000)
    renderer = (
        synth.PersistentSynth(definition, voices=1)
        if backend == "persistent"
        else synth.OfflineSynth(definition, backend)
    )
    first = renderer.advance(actions, 0, split)
    snapshot = renderer.snapshot()
    middle = renderer.advance([], split, replay_end)
    renderer.restore(snapshot)
    np.testing.assert_array_equal(renderer.advance([], split, replay_end), middle)
    tail = renderer.advance([stop], replay_end, 48000)
    partitioned = np.vstack((first, middle, tail))
    np.testing.assert_allclose(partitioned, whole, atol=1e-10, rtol=1e-9)
    check_audio(
        tmp_path / f"quantize-{scope}-{step}-{origin}-{backend}.wav", whole, expected
    )

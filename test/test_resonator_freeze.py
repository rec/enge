from pathlib import Path

import numpy as np
from test_effects import graph_input
from test_resonant_delay import replay_resonance
from ufor import audio_effects
from ufor.samples.processing import FilterResponse, ResonantFilter

from enge import effects


def test_resonator_freeze_retains_the_selected_mode_past_excitation_end(
    tmp_path: Path,
) -> None:
    rate = 48000
    end = 14003
    phase = 2 * np.pi * np.arange(rate) / rate
    low, high = 750, 3000
    source = np.column_stack(
        [0.2 * (np.sin(low * phase) + np.sin(high * phase)), 0.1 * np.cos(low * phase)]
    )
    source[end:] = 0
    graph = effects.serial_graph(
        audio_effects.AttachmentScope.master,
        graph_input(),
        [
            audio_effects.Filter(
                name="mode",
                filters=[
                    ResonantFilter(
                        name="selected-mode",
                        response=FilterResponse.bandpass,
                        cutoff_hz=low,
                        q=12,
                    )
                ],
            ),
            audio_effects.SpectralFreeze(name="retain"),
        ],
        rate,
    )
    actions: list[audio_effects.EffectAction] = [
        audio_effects.FreezeAction(
            tick=12003, ordinal=0, processor="retain", frozen=True
        ),
        audio_effects.InputEndAction(tick=end, ordinal=0, input="main"),
        audio_effects.FreezeAction(
            tick=36501, ordinal=0, processor="retain", frozen=False
        ),
    ]
    prepared = effects.prepare(graph, rate)
    renderer = effects.OfflineEffects(prepared)
    expected = renderer.advance({"main": source}, actions, 0, rate)
    assert renderer.drained
    window = slice(22016, 26112)
    mode, rejected = (
        abs(np.vdot(np.exp(1j * f * phase[window]), expected[window, 0]))
        for f in (low, high)
    )
    assert mode > 100
    assert mode > 20 * rejected
    assert not np.any(expected[39000:])
    replay_resonance(tmp_path, graph, source, actions, expected, True)

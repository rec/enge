from pathlib import Path

import numpy as np
import pytest
from test_synth import check_audio

from enge.restoration import Span, repair_band


@pytest.mark.parametrize("reference", [None, 1])
def test_remove_whistle_without_erasing_shared_note_or_other_channel(
    tmp_path: Path, reference: int | None
) -> None:
    phase = 2 * np.pi * np.arange(48000) / 48000
    note = 0.1 * np.sin(3000 * phase)
    clean = np.column_stack(
        [
            note + 0.2 * np.sin(750 * phase),
            note - 0.12 * np.cos(9000 * phase),
        ]
    )
    span = Span(channel=0, start=5011, stop=42033)
    damaged = clean.copy()
    start, stop = span.start + 384, span.stop - 384
    damaged[start:stop, 0] += (
        0.3 * np.sin(3750 * phase[start:stop]) * np.hanning(stop - start)
    )
    damaged.setflags(write=False)
    repaired = repair_band(damaged, span, 2600, 4200, reference_channel=reference)
    np.testing.assert_array_equal(repaired[:, 1], damaged[:, 1])
    np.testing.assert_array_equal(repaired[: span.start + 1], damaged[: span.start + 1])
    np.testing.assert_array_equal(repaired[span.stop - 1 :], damaged[span.stop - 1 :])
    check_audio(tmp_path / f"whistle-{reference}.wav", repaired, clean, atol=0.001)

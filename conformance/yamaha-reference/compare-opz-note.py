"""Compare native register captures with the public note and its components."""

import csv
import sys
import wave
from itertools import product
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from tyro import cli
from ufor import tx81z

from enge.yamaha import TX81ZRenderer, TX81ZState, tx81z_dac, tx81z_operator_ticks
from enge.yamaha_lfo import TX81ZLFOContext


class Comparison(BaseModel, frozen=True):
    source: Path
    modulation: bool = False

    def run(self) -> None:
        table = csv.writer(sys.stdout, lineterminator="\n")
        table.writerow(
            [
                "algorithm",
                "feedback",
                "profile",
                "reference_peak",
                "public_relative_rms",
                "public_max_units",
                "public_mismatches",
                "native_mismatches",
                "native_max_units",
            ]
        )
        ticks = np.arange(1, 48001) * 3579545 // (64 * 48000)
        mismatches = 0
        profiles = range(2, 6) if self.modulation else range(2)
        feedbacks = (0, 7) if self.modulation else range(8)
        for algorithm, feedback, profile in product(range(1, 9), feedbacks, profiles):
            stem = self.source / f"note-{algorithm}-{feedback}-{profile}"
            expected = np.fromfile(stem.with_suffix(".i32"), dtype="=i4")
            if (
                expected.shape != (48000,)
                or not np.any(expected[:24000])
                or not np.any(expected[24000:])
            ):
                raise ValueError(f"Invalid one-second note capture in {stem}")
            note = prepare_note(algorithm, feedback, profile)
            clock = TX81ZLFOContext(note.voice) if self.modulation else None
            if clock is not None:
                clock.keydown()
            head = note.render(24000, clock.advance_ticks(24000) if clock else None)
            note.release()
            raw = np.concatenate(
                [
                    head,
                    note.render(24000, clock.advance_ticks(24000) if clock else None),
                ]
            )
            public = tx81z_dac(raw[:, 0]) * 32768
            native = (
                None
                if self.modulation
                else native_control(prepare_note(algorithm, feedback, profile), ticks)
            )
            relative_rms = np.linalg.norm(public - expected) / np.linalg.norm(expected)
            public_errors = int(np.count_nonzero(public != expected))
            native_errors = (
                int(np.count_nonzero(native != expected)) if native is not None else 0
            )
            mismatches += public_errors + native_errors
            table.writerow(
                [
                    algorithm,
                    feedback,
                    profile,
                    int(np.max(np.abs(expected))),
                    f"{relative_rms:.12f}",
                    int(np.max(np.abs(public - expected))),
                    public_errors,
                    native_errors if native is not None else "",
                    int(np.max(np.abs(native - expected)))
                    if native is not None
                    else "",
                ]
            )
            if profile == 0 and (algorithm, feedback) in ((8, 0), (1, 7)):
                for name, samples in (("ymfm", expected), ("public", public)):
                    with wave.open(
                        str(stem.with_name(f"note-{algorithm}-{feedback}-{name}.wav")),
                        "wb",
                    ) as output:
                        output.setparams((1, 2, 48000, 48000, "NONE", ""))
                        output.writeframes(samples.astype("<i2").tobytes())
        if mismatches:
            sys.exit(f"{mismatches} differing sample comparisons")


def prepare_note(algorithm: int, feedback: int, profile: int) -> TX81ZRenderer:
    raw, extra = bytearray(93), bytearray(23)
    for i in range(4):
        raw[i * 13 : i * 13 + 5] = bytes(
            [20, 16, 0, 15, 10] if profile else [31, 12, 4, 9, 7]
        )
        raw[i * 13 + 10 : i * 13 + 13] = bytes(
            [99, 4 + i if profile else 4, [0, 2, 4, 6][i] if profile else 3]
        )
        if profile:
            extra[i * 5 + 2 : i * 5 + 5] = bytes(
                [[0, 3, 8, 15][i], [0, 1, 4, 7][i], [0, 2, 1, 0][i]]
            )
    raw[52], raw[53], raw[62] = algorithm - 1, feedback, 24
    if profile >= 2:
        waveform = profile - 2
        full = waveform >= 2
        raw[54:62] = bytes(
            [
                75,
                0,
                99 if full else 50,
                99 if full else 50,
                1,
                waveform,
                7 if full else 4,
                3 if full else 2,
            ]
        )
        for i in range(4):
            raw[i * 13 + 8] = int(i % 2 == 0)
    return TX81ZRenderer(
        tx81z.TX81ZVoice(data=bytes(raw)),
        tx81z.TX81ZAdditional(data=bytes(extra)),
        69,
        127,
    )


def native_control(note: TX81ZRenderer, ticks: np.ndarray) -> np.ndarray:
    """Drive production components at chip cadence using prepared native steps."""
    release = 3579545 // 128
    first = note.envelopes.attenuation_ticks(release)
    note.release()
    tail = note.envelopes.attenuation_ticks(int(ticks[-1]) - release)
    raw = np.concatenate([first, tail])
    shifted = raw >> np.array([e.shift for e in note.envelopes.envelopes])
    gains = 2 ** (-shifted / 64) * note.levels
    gains[raw > 896] = 0
    steps = np.rint(note.frequencies * (64 * 2**20 / 3579545)).astype(int)
    chip_rows, _ = tx81z_operator_ticks(
        note.voice.algorithm,
        note.waveforms,
        TX81ZState(),
        np.broadcast_to(steps, gains.shape),
        gains,
        feedback=note.voice.feedback,
    )
    return tx81z_dac(chip_rows[ticks - 1, 0]) * 32768


if __name__ == "__main__":
    cli(Comparison, prog="compare-opz-note.py").run()

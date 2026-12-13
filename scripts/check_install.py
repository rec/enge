"""Verify an installed enge wheel from outside the source checkout."""

from importlib.metadata import distribution
from pathlib import Path

import tyro
from pydantic import BaseModel
from ufor.synth import SynthInstrumentScore

from enge import _native, synth
from enge.presets import Patch


class CheckInstall(BaseModel, frozen=True):
    rubberband: bool = False


def check_install(settings: CheckInstall) -> None:
    package = distribution("enge")
    installed = {Path(p.locate()).resolve() for p in package.files or ()}
    for module in (synth, _native):
        if Path(module.__file__).resolve() not in installed:
            raise RuntimeError(f"{module.__name__} loaded outside the installed wheel")
    if hasattr(_native, "rubberband_stretch") != settings.rubberband:
        raise RuntimeError("Unexpected Rubber Band build profile")
    for name in ("RUBBERBAND-NOTICE.md", "RUBBERBAND-COPYING"):
        if not any(p.name == name and p.is_file() for p in installed):
            raise RuntimeError(f"Missing wheel license file {name}")
    document, _ = Patch(engine="synth").prepare_score(48000)
    if (
        not isinstance(document, SynthInstrumentScore)
        or synth.prepare(document).sample_rate != 48000
    ):
        raise RuntimeError("Could not prepare a 48 kHz oscillator score")


if __name__ == "__main__":
    check_install(tyro.cli(CheckInstall, prog="check_install.py"))

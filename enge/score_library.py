"""Prepare instrument definitions from a local or host-provided uFor library."""

from pathlib import Path

from pydantic import TypeAdapter
from ufor.library import Library
from ufor.samples.instrument import SampleInstrumentScore
from ufor.synth import SynthInstrumentScore

from . import _native


def materialize_instrument(
    library: Library | Path, selector: str
) -> SynthInstrumentScore | SampleInstrumentScore:
    """Resolve Envelfo uses from a Library or an explicit library.toml path."""
    document = _native.materialize_instrument(selector, *_library_source(library))
    return TypeAdapter(SynthInstrumentScore | SampleInstrumentScore).validate_json(
        document, context={"portable": True}
    )


def _library_source(
    library: Library | Path,
) -> tuple[
    Path | list[tuple[str, str, str | None, str | None, list[str], str | None]], int
]:
    if isinstance(library, Path):
        return library, 128
    entries = [
        (
            e.library,
            e.address,
            e.sha256,
            e.name,
            e.tags,
            e.score.model_dump_json() if e.score is not None else None,
        )
        for e in library.entries.values()
    ]
    return entries, library.max_depth

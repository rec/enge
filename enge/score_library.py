"""Prepare instrument definitions from a host-provided uFor score library."""

from pydantic import TypeAdapter
from ufor.library import Library
from ufor.samples.instrument import SampleInstrumentScore
from ufor.synth import SynthInstrumentScore

from . import _native


def materialize_instrument(
    library: Library, selector: str
) -> SynthInstrumentScore | SampleInstrumentScore:
    """Resolve an instrument's Envelfo uses through Rust uFor before rendering."""
    document = _native.materialize_instrument(
        selector, _authored_entries(library), library.max_depth
    )
    return TypeAdapter(SynthInstrumentScore | SampleInstrumentScore).validate_json(
        document, context={"portable": True}
    )


def _authored_entries(
    library: Library,
) -> list[tuple[str, str, str | None, str | None, list[str], str | None]]:
    return [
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

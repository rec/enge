"""Prepare instrument definitions from a local or host-provided uFor library."""

from pathlib import Path

from ufor.codec import parse_score
from ufor.library import Library
from ufor.samples.instrument import SampleInstrumentScore
from ufor.synth import SynthInstrumentScore

from . import _native


def materialize_instrument(
    library: Library | Path | _native.PreparedScoreLibrary, selector: str
) -> SynthInstrumentScore | SampleInstrumentScore:
    """Resolve an instrument's Envelfo uses from the supplied score library."""
    document = prepare_library(library).materialize_instrument(selector)
    score = parse_score(document, format="json")
    if not isinstance(score, (SynthInstrumentScore, SampleInstrumentScore)):
        raise ValueError("Expected a materialized instrument score")
    return score


def prepare_library(
    library: Library | Path | _native.PreparedScoreLibrary,
) -> _native.PreparedScoreLibrary:
    """Load a reusable Rust score library from host entries or library.toml."""
    if isinstance(library, _native.PreparedScoreLibrary):
        return library
    if isinstance(library, Path):
        return _native.PreparedScoreLibrary(library, 128)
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
    return _native.PreparedScoreLibrary(entries, library.max_depth)

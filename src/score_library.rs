//! Native preparation from the host's authored uFor library entries.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ufor::codec::{self, Format};
use ufor::envelfo::PreparationLimits;
use ufor::error::Error;
use ufor::library::{Entry, Library};
use ufor::score::Score;

pub(crate) type ScoreLibraryEntry = (
    String,
    String,
    Option<String>,
    Option<String>,
    Vec<String>,
    Option<String>,
);

pub(crate) fn prepare(
    entries: Vec<ScoreLibraryEntry>,
    max_depth: usize,
    limits: PreparationLimits,
) -> Result<Library, Error> {
    if entries.len() > limits.max_records() {
        return Err(Error::Limit("score library entries"));
    }
    let entries = entries
        .into_iter()
        .map(|(library, address, sha256, name, tags, document)| {
            // Reserve unsupported declarations' identities during selection.
            if let Some(score) = document
                .as_deref()
                .and_then(|text| codec::parse_score(text, Format::Json, limits).ok())
            {
                Entry::new(library, address, sha256, score)
            } else {
                Entry::unavailable(library, address, sha256, name, tags)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Library::new(entries, max_depth, limits)
}

#[pyfunction]
pub(crate) fn materialize_instrument(
    selector: &str,
    entries: Vec<ScoreLibraryEntry>,
    max_depth: usize,
) -> PyResult<String> {
    let limits = PreparationLimits::default();
    let materialize = || {
        let selector = selector.parse()?;
        let library = prepare(entries, max_depth, limits)?;
        let score = library.materialize(&selector, limits)?;
        if !matches!(score, Score::Instrument(_) | Score::SynthInstrument(_)) {
            return Err(Error::Invalid("expected an instrument score".into()));
        }
        codec::score_text(&score, Format::Json)
    };
    materialize().map_err(|error| PyValueError::new_err(error.to_string()))
}

//! Native preparation from local files or host-provided uFor entries.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;
use ufor::codec::{self, Format};
use ufor::envelfo::PreparationLimits;
use ufor::error::Error;
use ufor::library::{Entry, Library, files};
use ufor::score::Score;

type ScoreLibraryEntry = (
    String,
    String,
    Option<String>,
    Option<String>,
    Vec<String>,
    Option<String>,
);

#[derive(FromPyObject)]
pub(crate) enum LibrarySource {
    Configuration(PathBuf),
    Entries(Vec<ScoreLibraryEntry>),
}

fn prepare(
    source: LibrarySource,
    max_depth: usize,
    limits: PreparationLimits,
) -> Result<Library, Error> {
    let entries = match source {
        LibrarySource::Configuration(config) => {
            return files::read(&config, max_depth, files::FileLimits::default(), limits);
        }
        LibrarySource::Entries(entries) => entries,
    };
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

#[pyclass(frozen)]
pub(crate) struct PreparedScoreLibrary(pub(crate) Library);

#[pymethods]
impl PreparedScoreLibrary {
    #[new]
    fn new(source: LibrarySource, max_depth: usize) -> PyResult<Self> {
        prepare(source, max_depth, PreparationLimits::default())
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn materialize_instrument(&self, selector: &str) -> PyResult<String> {
        let materialize = || {
            let selector = selector.parse()?;
            let score = self
                .0
                .materialize(&selector, PreparationLimits::default())?;
            if !matches!(score, Score::Instrument(_) | Score::SynthInstrument(_)) {
                return Err(Error::Invalid("expected an instrument score".into()));
            }
            codec::score_text(&score, Format::Json)
        };
        materialize().map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[pyo3(signature = (selector, outputs, start, end=None, cue=None, ring_out=false))]
    fn prepare_arrangement(
        &self,
        selector: &str,
        outputs: Vec<String>,
        start: i64,
        end: Option<i64>,
        cue: Option<&str>,
        ring_out: bool,
    ) -> PyResult<(String, Vec<crate::arrangement::ArrangementGain>)> {
        crate::arrangement::prepare(&self.0, selector, outputs, start, end, cue, ring_out)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

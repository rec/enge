//! Canonical DSP state at the portable offline snapshot boundary.

use super::spectral_transform::SpectralTransform;
use super::{EffectRuntime, EffectSnapshot, looper, pitch_tracker};
use numpy::ndarray::{ArrayView2, ArrayViewMut2, Axis, Slice};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use realfft::num_complex::Complex;
use ufor::effects::actions::LooperCommand;
use ufor::effects::delay::ReadHead;
use ufor::effects::frequency_shifter::TAIL_FRAMES;
use ufor::effects::mix::SelectorFade;
use ufor::effects::peak::OctaveState;
use ufor::effects::{SPECTRAL_DELAY_MAGNITUDE_FLOOR, SPECTRAL_FREEZE_WINDOW_FRAMES};

impl EffectRuntime {
    pub(crate) fn snapshot(&self) -> EffectSnapshot {
        EffectSnapshot {
            kinds: self.kinds.clone(),
            rate: self.rate,
            main_input: self.main_input,
            tail_thresholds: self.tail_thresholds.clone(),
            ended: self.ended.clone(),
            stopped: self.stopped,
            widths: self.widths.clone(),
            input_routes: self.input_routes.clone(),
            sources: self.sources.clone(),
            port_names: self.port_names.clone(),
            controls: self.controls.clone(),
            follower_levels: self.follower_levels.clone(),
            held_follower_levels: self.held_follower_levels.clone(),
            pitch_trackers: self.pitch_trackers.clone(),
            output_source: self.output_source,
            parameters: self.parameters.clone(),
            generators: self.generators.clone(),
            ramps: self.ramps.clone(),
            filter_rows: self.filter_rows.clone(),
            filter_states: self.filter_states.clone(),
            granulators: self.granulators.clone(),
            tap_delays: self.tap_delays.clone(),
            modulated_delays: self.modulated_delays.clone(),
            reductions: self.reductions.clone(),
            reverbs: self.reverbs.clone(),
            waveshapers: self.waveshapers.clone(),
            rectifiers: self.rectifiers.clone(),
            lofi: self.lofi.clone(),
            auto_pans: self.auto_pans.clone(),
            peak_follower_limiters: self.peak_follower_limiters.clone(),
            oversampled_gates: self.oversampled_gates.clone(),
            oversampled_compressors: self.oversampled_compressors.clone(),
            sympathetic_strings: self.sympathetic_strings.clone(),
            modal_banks: self.modal_banks.clone(),
            hysteresis_distortions: self.hysteresis_distortions.clone(),
            plate_reverbs: self.plate_reverbs.clone(),
            frequency_shifters: self.frequency_shifters.clone(),
            captured_buffers: self.captured_buffers.clone(),
            loopers: self.loopers.clone(),
            spectral_freezes: self.spectral_freezes.clone(),
            spectral_blurs: self.spectral_blurs.clone(),
            spectral_delays: self.spectral_delays.clone(),
            spectral_morphs: self.spectral_morphs.clone(),
            click_reducers: self.click_reducers.clone(),
            spectral_denoisers: self.spectral_denoisers.clone(),
            phasers: self.phasers.clone(),
            highpasses: self.highpasses.clone(),
            resonants: self.resonants.clone(),
            convolutions: self.convolutions.clone(),
            bitcrushers: self.bitcrushers.clone(),
            octaves: self.octaves.clone(),
            limiters: self.limiters.clone(),
            transients: self.transients.clone(),
            multibands: self.multibands.clone(),
            mixers: self.mixers.clone(),
            gates: self.gates.clone(),
            expansion_gains: self.expansion_gains.clone(),
            alignment: self.alignment.clone(),
            control_delays: self.control_delays.clone(),
        }
    }

    pub(crate) fn validate_snapshot(&self, snapshot: &EffectSnapshot) -> PyResult<()> {
        if self.kinds != snapshot.kinds
            || self.rate != snapshot.rate
            || self.main_input != snapshot.main_input
            || self.tail_thresholds != snapshot.tail_thresholds
            || self.widths != snapshot.widths
            || self.input_routes != snapshot.input_routes
            || match (&self.generators, &snapshot.generators) {
                (Some(a), Some(b)) => {
                    a.targets != b.targets
                        || a.maps != b.maps
                        || a.route_plan != b.route_plan
                        || !a.bank.same_definition(&b.bank)
                }
                (None, None) => false,
                _ => true,
            }
            || self.sources != snapshot.sources
            || self.port_names != snapshot.port_names
            || self.controls.definitions != snapshot.controls.definitions
            || self.output_source != snapshot.output_source
            || self.filter_rows != snapshot.filter_rows
            || self
                .spectral_delays
                .iter()
                .zip(&snapshot.spectral_delays)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .spectral_blurs
                .iter()
                .zip(&snapshot.spectral_blurs)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => {
                        a.radius != b.radius || a.magnitudes.raw_dim() != b.magnitudes.raw_dim()
                    }
                    (None, None) => false,
                    _ => true,
                })
            || self.granulators.len() != snapshot.granulators.len()
            || self.tap_delays.len() != snapshot.tap_delays.len()
            || self.modulated_delays.len() != snapshot.modulated_delays.len()
            || self.highpasses.len() != snapshot.highpasses.len()
            || self.mixers.len() != snapshot.mixers.len()
            || self
                .mixers
                .iter()
                .zip(&snapshot.mixers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .limiters
                .iter()
                .zip(&snapshot.limiters)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => a.history.raw_dim() != b.history.raw_dim(),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .convolutions
                .iter()
                .zip(&snapshot.convolutions)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .resonants
                .iter()
                .zip(&snapshot.resonants)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .highpasses
                .iter()
                .zip(&snapshot.highpasses)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .phasers
                .iter()
                .zip(&snapshot.phasers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .plate_reverbs
                .iter()
                .zip(&snapshot.plate_reverbs)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .hysteresis_distortions
                .iter()
                .zip(&snapshot.hysteresis_distortions)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .modal_banks
                .iter()
                .zip(&snapshot.modal_banks)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .sympathetic_strings
                .iter()
                .zip(&snapshot.sympathetic_strings)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .oversampled_compressors
                .iter()
                .zip(&snapshot.oversampled_compressors)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .oversampled_gates
                .iter()
                .zip(&snapshot.oversampled_gates)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .peak_follower_limiters
                .iter()
                .zip(&snapshot.peak_follower_limiters)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .auto_pans
                .iter()
                .zip(&snapshot.auto_pans)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_definition(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .lofi
                .iter()
                .zip(&snapshot.lofi)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .rectifiers
                .iter()
                .zip(&snapshot.rectifiers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .waveshapers
                .iter()
                .zip(&snapshot.waveshapers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .frequency_shifters
                .iter()
                .zip(&snapshot.frequency_shifters)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .captured_buffers
                .iter()
                .zip(&snapshot.captured_buffers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .loopers
                .iter()
                .zip(&snapshot.loopers)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .reverbs
                .iter()
                .zip(&snapshot.reverbs)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => a
                        .lines
                        .iter()
                        .map(Vec::len)
                        .ne(b.lines.iter().map(Vec::len)),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .granulators
                .iter()
                .zip(&snapshot.granulators)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => !a.same_capacity(b),
                    (None, None) => false,
                    _ => true,
                })
            || self
                .modulated_delays
                .iter()
                .zip(&snapshot.modulated_delays)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => {
                        a.history.raw_dim() != b.history.raw_dim()
                            || a.waveform != b.waveform
                            || a.phase_offsets != b.phase_offsets
                            || a.state_floor != b.state_floor
                    }
                    (None, None) => false,
                    _ => true,
                })
            || self
                .tap_delays
                .iter()
                .zip(&snapshot.tap_delays)
                .any(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => {
                        a.history.raw_dim() != b.history.raw_dim()
                            || a.heads.len() != b.heads.len()
                            || a.fade_frames != b.fade_frames
                            || a.state_floor != b.state_floor
                            || match (&a.feedback_matrix, &b.feedback_matrix) {
                                (Some(a), Some(b)) => !a.same_coefficients(b),
                                (None, None) => false,
                                _ => true,
                            }
                            || match (&a.damping, &b.damping) {
                                (Some(a), Some(b)) => !a.same_capacity(b),
                                (None, None) => false,
                                _ => true,
                            }
                    }
                    (None, None) => false,
                    _ => true,
                })
            || self.parameters.raw_dim() != snapshot.parameters.raw_dim()
            || self
                .kinds
                .iter()
                .enumerate()
                .any(|(node, kind)| match *kind {
                    43 => self.parameters[[node, 0]] != snapshot.parameters[[node, 0]],
                    44 => [0, 3].into_iter().any(|slot| {
                        self.parameters[[node, slot]] != snapshot.parameters[[node, slot]]
                    }),
                    14 => self.parameters.get((node, 6)) != snapshot.parameters.get((node, 6)),
                    29 => self.parameters[[node, 8]] != snapshot.parameters[[node, 8]],
                    45 => [0, 3, 4, 6].into_iter().any(|slot| {
                        self.parameters[[node, slot]] != snapshot.parameters[[node, slot]]
                    }),
                    _ => false,
                })
            || self.crossfader_laws.iter().enumerate().any(|(node, law)| {
                law.is_some_and(|law| snapshot.parameters[[node, 3]] != f64::from(u8::from(law)))
            })
            || self.matrices.iter().enumerate().any(|(node, matrix)| {
                matrix
                    .as_ref()
                    .is_some_and(|matrix| !matrix.matches_parameters(snapshot.parameters.row(node)))
            })
            || self.filter_states.raw_dim() != snapshot.filter_states.raw_dim()
        {
            return Err(PyValueError::new_err(
                "Snapshot belongs to a different live effect graph",
            ));
        }
        Ok(())
    }

    pub(crate) fn restore(&mut self, snapshot: &EffectSnapshot) -> PyResult<()> {
        self.validate_snapshot(snapshot)?;
        self.parameters.assign(&snapshot.parameters);
        self.controls.clone_from(&snapshot.controls);
        self.follower_levels.clone_from(&snapshot.follower_levels);
        self.held_follower_levels
            .clone_from(&snapshot.held_follower_levels);
        self.pitch_trackers.clone_from(&snapshot.pitch_trackers);
        self.generators.clone_from(&snapshot.generators);
        self.ramps.assign(&snapshot.ramps);
        self.filter_states.assign(&snapshot.filter_states);
        self.granulators.clone_from(&snapshot.granulators);
        self.tap_delays.clone_from(&snapshot.tap_delays);
        self.modulated_delays.clone_from(&snapshot.modulated_delays);
        self.reductions.clone_from(&snapshot.reductions);
        self.reverbs.clone_from(&snapshot.reverbs);
        self.waveshapers.clone_from(&snapshot.waveshapers);
        self.rectifiers.clone_from(&snapshot.rectifiers);
        self.lofi.clone_from(&snapshot.lofi);
        self.auto_pans.clone_from(&snapshot.auto_pans);
        self.peak_follower_limiters
            .clone_from(&snapshot.peak_follower_limiters);
        self.oversampled_gates
            .clone_from(&snapshot.oversampled_gates);
        self.oversampled_compressors
            .clone_from(&snapshot.oversampled_compressors);
        self.modal_banks.clone_from(&snapshot.modal_banks);
        self.sympathetic_strings
            .clone_from(&snapshot.sympathetic_strings);
        self.hysteresis_distortions
            .clone_from(&snapshot.hysteresis_distortions);
        self.plate_reverbs.clone_from(&snapshot.plate_reverbs);
        self.frequency_shifters
            .clone_from(&snapshot.frequency_shifters);
        self.captured_buffers.clone_from(&snapshot.captured_buffers);
        self.loopers.clone_from(&snapshot.loopers);
        self.spectral_freezes.clone_from(&snapshot.spectral_freezes);
        self.spectral_blurs.clone_from(&snapshot.spectral_blurs);
        self.spectral_delays.clone_from(&snapshot.spectral_delays);
        self.spectral_morphs.clone_from(&snapshot.spectral_morphs);
        self.click_reducers.clone_from(&snapshot.click_reducers);
        self.spectral_denoisers
            .clone_from(&snapshot.spectral_denoisers);
        self.phasers.clone_from(&snapshot.phasers);
        self.highpasses.clone_from(&snapshot.highpasses);
        self.resonants.clone_from(&snapshot.resonants);
        self.convolutions.clone_from(&snapshot.convolutions);
        self.bitcrushers.clone_from(&snapshot.bitcrushers);
        self.octaves.clone_from(&snapshot.octaves);
        self.limiters.clone_from(&snapshot.limiters);
        self.transients.clone_from(&snapshot.transients);
        self.multibands.clone_from(&snapshot.multibands);
        self.mixers.clone_from(&snapshot.mixers);
        self.gates.clone_from(&snapshot.gates);
        self.expansion_gains.clone_from(&snapshot.expansion_gains);
        self.alignment.clone_from(&snapshot.alignment);
        self.control_delays.clone_from(&snapshot.control_delays);
        self.ended.clone_from(&snapshot.ended);
        self.stopped = snapshot.stopped;
        Ok(())
    }

    pub(super) fn export_processors<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut result = Vec::with_capacity(self.kinds.len());
        let inputs = self.input_routes.len();
        for (node, kind) in self.kinds.iter().enumerate() {
            let value = PyDict::new(py);
            let channels = self.widths[node + inputs];
            let alignment = PyDict::new(py);
            for (port, delay) in self.alignment[node].iter().enumerate() {
                if let Some(delay) = delay {
                    let state = PyDict::new(py);
                    state.set_item("history", rows(delay.history.view()))?;
                    state.set_item("write", delay.write)?;
                    state.set_item("remaining", delay.remaining)?;
                    alignment.set_item(&self.port_names[node][port], state)?;
                }
            }
            value.set_item("alignment", alignment)?;
            let controls = PyDict::new(py);
            for (parameter, delay) in self.control_delays[node].iter().enumerate() {
                if let Some(delay) = delay {
                    let state = PyDict::new(py);
                    state.set_item("history", &delay.history)?;
                    state.set_item("write", delay.write)?;
                    controls.set_item(parameter.to_string(), state)?;
                }
            }
            value.set_item("control_delays", controls)?;
            let bases = PyDict::new(py);
            for target in &self.controls.targets {
                if target.node != node {
                    continue;
                }
                if let Some(delay) = &target.base {
                    bases.set_item(target.parameter.to_string(), control_delay(py, delay)?)?;
                }
            }
            value.set_item("base_delays", bases)?;
            let routes = PyDict::new(py);
            for route in &self.controls.routes {
                if self.controls.targets[route.target].node != node {
                    continue;
                }
                if let Some(delay) = &route.delay {
                    routes.set_item(&route.name, control_delay(py, delay)?)?;
                }
            }
            value.set_item("route_delays", routes)?;
            value.set_item("follower_level", self.follower_levels[node])?;
            if let Some(level) = self.held_follower_levels[node] {
                value.set_item("held_follower_level", level)?;
            }
            match kind {
                27 => {
                    let buffer = self.captured_buffers[node]
                        .as_ref()
                        .expect("prepared captured buffer");
                    let state = PyDict::new(py);
                    state.set_item("history", rows(buffer.history.view()))?;
                    state.set_item("write", buffer.write)?;
                    state.set_item("count", buffer.count)?;
                    let mut regions = Vec::with_capacity(2);
                    for region in &buffer.regions {
                        let value = PyDict::new(py);
                        value.set_item("samples", rows(region.samples.view()))?;
                        value.set_item("cursor", region.cursor)?;
                        value.set_item("active", region.active)?;
                        value.set_item("gain", region.gain)?;
                        value.set_item("target", region.target)?;
                        value.set_item("step", region.step)?;
                        value.set_item("remaining", region.remaining)?;
                        regions.push(value);
                    }
                    state.set_item("regions", regions)?;
                    let mut pending = Vec::with_capacity(buffer.pending.len());
                    for command in &buffer.pending {
                        let value = PyDict::new(py);
                        value.set_item("frame", command.frame)?;
                        value.set_item("release", command.release)?;
                        pending.push(value);
                    }
                    state.set_item("pending", pending)?;
                    value.set_item("captured_buffer", state)?;
                }
                28 => {
                    let buffer = self.loopers[node].as_ref().expect("prepared looper");
                    let state = PyDict::new(py);
                    state.set_item("samples", rows(buffer.samples.view()))?;
                    state.set_item(
                        "mode",
                        match buffer.mode {
                            looper::Mode::Idle => "idle",
                            looper::Mode::Recording => "recording",
                            looper::Mode::Playing => "playing",
                        },
                    )?;
                    state.set_item("length", buffer.length)?;
                    state.set_item("cursor", buffer.cursor)?;
                    let mut pending = Vec::with_capacity(buffer.pending.len());
                    for action in &buffer.pending {
                        let value = PyDict::new(py);
                        value.set_item("frame", action.frame)?;
                        value.set_item(
                            "command",
                            match action.command {
                                LooperCommand::Record => "record",
                                LooperCommand::Play => "play",
                                LooperCommand::Stop => "stop",
                            },
                        )?;
                        pending.push(value);
                    }
                    state.set_item("pending", pending)?;
                    value.set_item("looper", state)?;
                }
                29 => {
                    let freeze = self.spectral_freezes[node]
                        .as_ref()
                        .expect("prepared spectral freeze");
                    let state = export_spectral_transform(py, &freeze.transform)?;
                    for (name, matrix) in [
                        ("previous_phase", &freeze.previous_phase),
                        ("previous_magnitude", &freeze.previous_magnitude),
                        ("held_phase", &freeze.held_phase),
                        ("held_magnitude", &freeze.held_magnitude),
                        ("phase_step", &freeze.phase_step),
                    ] {
                        state.set_item(name, rows(matrix.view()))?;
                    }
                    state.set_item("frozen", freeze.frozen)?;
                    value.set_item("spectral_freeze", state)?;
                }
                40 => {
                    let blur = self.spectral_blurs[node]
                        .as_ref()
                        .expect("prepared spectral blur");
                    let state = export_spectral_transform(py, &blur.transform)?;
                    state.set_item(
                        "magnitudes",
                        blur.magnitudes
                            .axis_iter(Axis(0))
                            .map(rows)
                            .collect::<Vec<_>>(),
                    )?;
                    value.set_item("spectral_blur", state)?;
                }
                41 => {
                    let delay = self.spectral_delays[node]
                        .as_ref()
                        .expect("prepared spectral delay");
                    let state = export_spectral_transform(py, &delay.transform)?;
                    state.set_item(
                        "delayed",
                        delay
                            .bands
                            .iter()
                            .map(|band| {
                                band.history
                                    .outer_iter()
                                    .map(|hop| {
                                        hop.rows()
                                            .into_iter()
                                            .map(|r| {
                                                r.iter().map(|c| [c.re, c.im]).collect::<Vec<_>>()
                                            })
                                            .collect::<Vec<_>>()
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>(),
                    )?;
                    state.set_item("active_bins", delay.active_bins)?;
                    value.set_item("spectral_delay", state)?;
                }
                42 => {
                    let morph = self.spectral_morphs[node]
                        .as_ref()
                        .expect("prepared spectral morph");
                    let state = export_spectral_transform(py, &morph.transform)?;
                    state.set_item("modulator", rows(morph.modulator.view()))?;
                    state.set_item("modulator_end_frame", morph.modulator_end_frame)?;
                    value.set_item("spectral_morph", state)?;
                }
                43 => {
                    let repair = self.click_reducers[node]
                        .as_ref()
                        .expect("prepared click reducer");
                    let state = PyDict::new(py);
                    state.set_item("previous", &repair.previous)?;
                    state.set_item("center", &repair.center)?;
                    state.set_item("available", repair.available)?;
                    value.set_item("click_reducer", state)?;
                }
                44 => {
                    let repair = self.spectral_denoisers[node]
                        .as_ref()
                        .expect("prepared spectral denoiser");
                    value.set_item(
                        "spectral_denoiser",
                        export_spectral_transform(py, &repair.transform)?,
                    )?;
                }
                45 => {
                    let tracker = self.pitch_trackers[node]
                        .as_ref()
                        .expect("prepared pitch tracker");
                    let state = PyDict::new(py);
                    state.set_item("history", &tracker.history)?;
                    state.set_item("write", tracker.write)?;
                    state.set_item("samples_in_group", tracker.samples_in_group)?;
                    state.set_item("group_value", tracker.group_value)?;
                    state.set_item("valid_groups", tracker.valid_groups)?;
                    state.set_item("level", tracker.level)?;
                    value.set_item("pitch_tracker", state)?;
                }
                24 => {
                    let multiband = self.multibands[node].as_ref().expect("prepared multiband");
                    let state = PyDict::new(py);
                    let memory = multiband
                        .integrators
                        .axis_iter(Axis(0))
                        .map(rows)
                        .collect::<Vec<_>>();
                    state.set_item("integrators", memory)?;
                    state.set_item("reductions", multiband.reductions)?;
                    value.set_item("multiband", state)?;
                }
                23 => {
                    let transient = self.transients[node]
                        .as_ref()
                        .expect("prepared transient shaper");
                    let state = PyDict::new(py);
                    state.set_item("fast", transient.detector.fast)?;
                    state.set_item("slow", transient.detector.slow)?;
                    value.set_item("transient", state)?;
                }
                22 => {
                    let limiter = self.limiters[node].as_ref().expect("prepared limiter");
                    let state = PyDict::new(py);
                    state.set_item("history", rows(limiter.history.view()))?;
                    state.set_item("write", limiter.write)?;
                    state.set_item("remaining", limiter.remaining)?;
                    state.set_item("gain", limiter.gain)?;
                    value.set_item("limiter", state)?;
                }
                21 => {
                    let octave = self.octaves[node]
                        .as_ref()
                        .expect("prepared octave divider");
                    let state = PyDict::new(py);
                    state.set_item(
                        "levels",
                        PyList::new(py, octave.states.iter().map(|s| s.level))?,
                    )?;
                    state.set_item(
                        "armed",
                        PyList::new(py, octave.states.iter().map(|s| s.armed))?,
                    )?;
                    state.set_item(
                        "positive",
                        PyList::new(py, octave.states.iter().map(|s| s.positive))?,
                    )?;
                    state.set_item(
                        "active",
                        PyList::new(py, octave.states.iter().map(|s| s.active))?,
                    )?;
                    value.set_item("octave", state)?;
                }
                20 => {
                    let crusher = self.bitcrushers[node]
                        .as_ref()
                        .expect("prepared bitcrusher");
                    let state = PyDict::new(py);
                    state.set_item("held", &crusher.held)?;
                    state.set_item("remaining", crusher.remaining)?;
                    value.set_item("bitcrusher", state)?;
                }
                19 => {
                    let convolution = self.convolutions[node]
                        .as_ref()
                        .expect("prepared convolution");
                    let state = PyDict::new(py);
                    state.set_item("input_block", rows(convolution.input.view()))?;
                    state.set_item("output_block", rows(convolution.output.view()))?;
                    state.set_item("overlap", rows(convolution.overlap.view()))?;
                    for (name, imaginary) in [("spectra_real", false), ("spectra_imag", true)] {
                        let cube = convolution
                            .spectra
                            .outer_iter()
                            .map(|m| {
                                m.rows()
                                    .into_iter()
                                    .map(|r| {
                                        r.iter()
                                            .map(|v| if imaginary { v.im } else { v.re })
                                            .collect::<Vec<_>>()
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>();
                        state.set_item(name, cube)?;
                    }
                    state.set_item("fill", convolution.fill)?;
                    state.set_item("slot", convolution.slot)?;
                    state.set_item("input_ended", convolution.input_ended)?;
                    state.set_item("tail_remaining", convolution.tail_remaining)?;
                    value.set_item("convolution", state)?;
                }
                18 => {
                    let resonant = self.resonants[node]
                        .as_ref()
                        .expect("prepared resonant delay");
                    let state = PyDict::new(py);
                    state.set_item("history", rows(resonant.history.view()))?;
                    state.set_item("write", resonant.write)?;
                    let tuning = PyDict::new(py);
                    tuning.set_item("memory", &resonant.tuning.memory)?;
                    state.set_item("tuning", tuning)?;
                    let damping = PyDict::new(py);
                    damping.set_item("memory", &resonant.damping.memory)?;
                    state.set_item("damping", damping)?;
                    value.set_item("resonant_delay", state)?;
                }
                2 | 25 => {
                    if *kind == 25 {
                        value.set_item("reduction_db", self.reductions[node])?;
                    }
                    let mut filters = Vec::new();
                    for (stage, filter) in self.filter_rows.iter().enumerate() {
                        if filter.node == node {
                            let state = PyDict::new(py);
                            state.set_item(
                                "integrators",
                                rows(
                                    self.filter_states
                                        .index_axis(Axis(0), stage)
                                        .slice_axis(Axis(0), Slice::from(..channels)),
                                ),
                            )?;
                            filters.push(state);
                        }
                    }
                    value.set_item("filter_states", filters)?;
                }
                3 => {
                    let granular = self.granulators[node]
                        .as_ref()
                        .expect("prepared granulator");
                    let history = (0..granular.history_len)
                        .map(|index| {
                            let row = (granular.history_write + granular.history.nrows()
                                - granular.history_len
                                + index)
                                % granular.history.nrows();
                            granular.history.row(row).to_vec()
                        })
                        .collect::<Vec<_>>();
                    let state = PyDict::new(py);
                    state.set_item("history", &history)?;
                    state.set_item("history_start", granular.history_start)?;
                    state.set_item("phase", granular.phase)?;
                    state.set_item("launch_counter", granular.counter)?;
                    state.set_item("frozen", granular.frozen)?;
                    state.set_item("frozen_start", granular.frozen_start)?;
                    state.set_item(
                        "frozen_history",
                        if granular.frozen { history } else { Vec::new() },
                    )?;
                    let mut grains = Vec::with_capacity(granular.active_count);
                    for index in &granular.order[..granular.active_count] {
                        let grain = &granular.grains[*index];
                        let value = PyDict::new(py);
                        value.set_item(
                            "samples",
                            rows(grain.samples.slice_axis(Axis(0), Slice::from(..grain.len))),
                        )?;
                        value.set_item("index", grain.index)?;
                        value.set_item("gain", grain.gain)?;
                        grains.push(value);
                    }
                    state.set_item("grains", grains)?;
                    value.set_item("granulator", state)?;
                }
                26 => {
                    let shifter = self.frequency_shifters[node]
                        .as_ref()
                        .expect("prepared frequency shifter");
                    let state = PyDict::new(py);
                    state.set_item("history", rows(shifter.history.view()))?;
                    state.set_item("write", shifter.write)?;
                    state.set_item("phase", shifter.phase)?;
                    state.set_item("remaining", shifter.remaining)?;
                    value.set_item("frequency_shifter", state)?;
                }
                4 => {
                    let shaper = self.waveshapers[node]
                        .as_ref()
                        .expect("prepared waveshaper");
                    let state = PyDict::new(py);
                    state.set_item(
                        "histories",
                        shaper
                            .histories
                            .iter()
                            .map(|v| rows(v.view()))
                            .collect::<Vec<_>>(),
                    )?;
                    state.set_item("writes", shaper.writes)?;
                    state.set_item("dry_history", rows(shaper.dry_history.view()))?;
                    state.set_item("dry_write", shaper.dry_write)?;
                    state.set_item("remaining", shaper.remaining)?;
                    value.set_item("waveshaper", state)?;
                }
                30 => {
                    let rectifier = self.rectifiers[node].as_ref().expect("prepared rectifier");
                    value.set_item("rectifier", rows(rectifier.states.view()))?;
                }
                31 => {
                    let lofi = self.lofi[node].as_ref().expect("prepared LoFi");
                    value.set_item("lofi", rows(lofi.states.view()))?;
                }
                32 => {
                    let pan = self.auto_pans[node].as_ref().expect("prepared auto-pan");
                    value.set_item("auto_pan_phase", pan.phase)?;
                }
                33 => {
                    let limiter = self.peak_follower_limiters[node]
                        .as_ref()
                        .expect("prepared peak follower limiter");
                    value.set_item("peak_follower_limiter", rows(limiter.states.view()))?;
                }
                34 => {
                    let gate = self.oversampled_gates[node]
                        .as_ref()
                        .expect("prepared oversampled gate");
                    value.set_item("oversampled_gate", rows(gate.states.view()))?;
                }
                35 => {
                    let compressor = self.oversampled_compressors[node]
                        .as_ref()
                        .expect("prepared oversampled compressor");
                    value.set_item("oversampled_compressor", rows(compressor.states.view()))?;
                }
                39 => {
                    let bank = self.modal_banks[node]
                        .as_ref()
                        .expect("prepared modal bank");
                    value.set_item("modal_bank", rows(bank.states.view()))?;
                }
                36 => {
                    let strings = self.sympathetic_strings[node]
                        .as_ref()
                        .expect("prepared sympathetic strings");
                    value.set_item("sympathetic_strings", rows(strings.states.view()))?;
                }
                37 => {
                    let distortion = self.hysteresis_distortions[node]
                        .as_ref()
                        .expect("prepared hysteresis distortion");
                    value.set_item("hysteresis_distortion", rows(distortion.states.view()))?;
                }
                38 => {
                    let plate = self.plate_reverbs[node]
                        .as_ref()
                        .expect("prepared plate reverb");
                    value.set_item("plate_reverb", plate.export_state())?;
                }
                5 | 8 | 17 => {
                    let delay = self.tap_delays[node].as_ref().expect("prepared tap delay");
                    let state = PyDict::new(py);
                    state.set_item("history", rows(delay.history.view()))?;
                    state.set_item("write", delay.write)?;
                    state.set_item("current", delay.current)?;
                    let mut heads = Vec::with_capacity(delay.heads.len());
                    for head in &delay.heads {
                        let value = PyDict::new(py);
                        value.set_item("delay_frames", head.delay)?;
                        value.set_item("gain", head.gain)?;
                        value.set_item("step", head.step)?;
                        value.set_item("remaining", head.remaining)?;
                        value.set_item("active", head.active)?;
                        heads.push(value);
                    }
                    state.set_item("heads", heads)?;
                    if matches!(*kind, 5 | 17) {
                        if let Some(damping) = &delay.damping {
                            let value = PyDict::new(py);
                            value.set_item("memory", &damping.memory)?;
                            state.set_item("damping", value)?;
                        } else {
                            state.set_item("damping", py.None())?;
                        }
                    }
                    if *kind == 8 {
                        let reverb = self.reverbs[node].as_ref().expect("prepared reverb");
                        let network = PyDict::new(py);
                        network.set_item("predelay", state)?;
                        network.set_item("lines", &reverb.lines)?;
                        network.set_item("writes", reverb.writes)?;
                        network.set_item("damping", reverb.damping)?;
                        network.set_item("non_silent", reverb.non_silent + delay.non_silent)?;
                        value.set_item("reverb", network)?;
                    } else {
                        value.set_item("tap_delay", state)?;
                    }
                }
                6 => {
                    let delay = self.modulated_delays[node]
                        .as_ref()
                        .expect("prepared modulated delay");
                    let state = PyDict::new(py);
                    state.set_item("history", rows(delay.history.view()))?;
                    state.set_item("write", delay.write)?;
                    state.set_item("phase", delay.phase)?;
                    value.set_item("modulated_delay", state)?;
                }
                7 => value.set_item("reduction_db", self.reductions[node])?,
                9 => {
                    let phaser = self.phasers[node].as_ref().expect("prepared phaser");
                    let state = PyDict::new(py);
                    state.set_item("stages", rows(phaser.stages.view()))?;
                    state.set_item("feedback", &phaser.feedback)?;
                    value.set_item("phaser", state)?;
                }
                10 => {
                    let state = PyDict::new(py);
                    state.set_item(
                        "memory",
                        &self.highpasses[node]
                            .as_ref()
                            .expect("prepared highpass")
                            .memory,
                    )?;
                    value.set_item("highpass", state)?;
                }
                15 => {
                    let gate = self.gates[node].as_ref().expect("prepared gate");
                    let state = PyDict::new(py);
                    state.set_item("gain", gate.gain)?;
                    state.set_item("opened", gate.opened)?;
                    state.set_item("elapsed", gate.elapsed)?;
                    value.set_item("gate", state)?;
                }
                16 => value.set_item("expansion_gain", self.expansion_gains[node])?,
                12 => {
                    let mixer = self.mixers[node].as_ref().expect("prepared mixer");
                    let state = PyDict::new(py);
                    let fades = mixer
                        .fades
                        .iter()
                        .map(|fade| {
                            let value = PyDict::new(py);
                            value.set_item("value", fade.value)?;
                            value.set_item("target", fade.target)?;
                            value.set_item("step", fade.step)?;
                            value.set_item("remaining", fade.remaining)?;
                            Ok(value)
                        })
                        .collect::<PyResult<Vec<_>>>()?;
                    state.set_item("fades", fades)?;
                    value.set_item("mixer", state)?;
                }
                _ => {}
            }
            result.push(value);
        }
        Ok(result)
    }

    pub(super) fn import_processors(
        &mut self,
        values: Vec<Bound<'_, PyDict>>,
        frame: usize,
        mut snapshot: EffectSnapshot,
    ) -> PyResult<()> {
        if values.len() != self.kinds.len() {
            return Err(PyValueError::new_err("Invalid native effect snapshot"));
        }
        let inputs = self.input_routes.len();
        for (node, (kind, value)) in self.kinds.iter().zip(&values).enumerate() {
            let channels = self.widths[node + inputs];
            let controls = field(value, "control_delays")?;
            let controls = controls.cast::<PyDict>()?;
            if controls.len()
                != snapshot.control_delays[node]
                    .iter()
                    .filter(|v| v.is_some())
                    .count()
            {
                return Err(PyValueError::new_err(
                    "Invalid control compensation snapshot",
                ));
            }
            for (parameter, delay) in snapshot.control_delays[node].iter_mut().enumerate() {
                if let Some(delay) = delay {
                    let state = field(controls, &parameter.to_string())?;
                    let state = state.cast::<PyDict>()?;
                    let history: Vec<f64> = field(state, "history")?.extract()?;
                    let write: usize = field(state, "write")?.extract()?;
                    if history.len() != delay.history.len()
                        || history.iter().any(|value| !value.is_finite())
                        || write >= history.len()
                    {
                        return Err(PyValueError::new_err("Invalid control compensation clock"));
                    }
                    delay.history = history;
                    delay.write = write;
                }
            }
            let alignment = field(value, "alignment")?;
            let alignment = alignment.cast::<PyDict>()?;
            if alignment.len()
                != snapshot.alignment[node]
                    .iter()
                    .filter(|v| v.is_some())
                    .count()
            {
                return Err(PyValueError::new_err("Invalid effect alignment snapshot"));
            }
            for (port, delay) in snapshot.alignment[node].iter_mut().enumerate() {
                if let Some(delay) = delay {
                    let state = field(alignment, &self.port_names[node][port])?;
                    let state = state.cast::<PyDict>()?;
                    restore_rows(
                        delay.history.view_mut(),
                        field(state, "history")?.extract()?,
                    )?;
                    delay.write = field(state, "write")?.extract()?;
                    delay.remaining = field(state, "remaining")?.extract()?;
                    if delay.write >= delay.history.nrows()
                        || delay.remaining > delay.history.nrows()
                    {
                        return Err(PyValueError::new_err("Invalid effect alignment clock"));
                    }
                }
            }
            match kind {
                24 => {
                    let state = field(value, "multiband")?;
                    let state = state.cast::<PyDict>()?;
                    let multiband = snapshot.multibands[node]
                        .as_mut()
                        .expect("prepared multiband");
                    let memory: Vec<Vec<Vec<f64>>> = field(state, "integrators")?.extract()?;
                    if memory.len() != 9 {
                        return Err(PyValueError::new_err("Invalid multiband snapshot"));
                    }
                    for (stage, values) in memory.into_iter().enumerate() {
                        restore_rows(multiband.integrators.index_axis_mut(Axis(0), stage), values)?;
                    }
                    let reductions: [f64; 3] = field(state, "reductions")?.extract()?;
                    if reductions.iter().any(|v| !v.is_finite() || *v > 0.0) {
                        return Err(PyValueError::new_err(
                            "Invalid multiband reduction snapshot",
                        ));
                    }
                    multiband.reductions = reductions;
                }
                23 => {
                    let state = field(value, "transient")?;
                    let state = state.cast::<PyDict>()?;
                    let transient = snapshot.transients[node]
                        .as_mut()
                        .expect("prepared transient shaper");
                    let fast: f64 = field(state, "fast")?.extract()?;
                    let slow: f64 = field(state, "slow")?.extract()?;
                    if !fast.is_finite() || !slow.is_finite() || fast < 0.0 || slow < 0.0 {
                        return Err(PyValueError::new_err("Invalid transient shaper snapshot"));
                    }
                    transient.detector.fast = fast;
                    transient.detector.slow = slow;
                }
                22 => {
                    let state = field(value, "limiter")?;
                    let state = state.cast::<PyDict>()?;
                    let limiter = snapshot.limiters[node].as_mut().expect("prepared limiter");
                    restore_rows(
                        limiter.history.view_mut(),
                        field(state, "history")?.extract()?,
                    )?;
                    limiter.write = field(state, "write")?.extract()?;
                    limiter.remaining = field(state, "remaining")?.extract()?;
                    limiter.gain = field(state, "gain")?.extract()?;
                    if limiter.write >= limiter.history.nrows()
                        || limiter.remaining >= limiter.history.nrows()
                        || !limiter.gain.is_finite()
                        || !(0.0..=1.0).contains(&limiter.gain)
                    {
                        return Err(PyValueError::new_err("Invalid limiter snapshot"));
                    }
                    limiter.rebuild_queue();
                }
                21 => {
                    let state = field(value, "octave")?;
                    let state = state.cast::<PyDict>()?;
                    let octave = snapshot.octaves[node]
                        .as_mut()
                        .expect("prepared octave divider");
                    let levels: Vec<f64> = field(state, "levels")?.extract()?;
                    let armed: Vec<bool> = field(state, "armed")?.extract()?;
                    let positive: Vec<bool> = field(state, "positive")?.extract()?;
                    let active: Vec<bool> = field(state, "active")?.extract()?;
                    if levels.len() != octave.states.len()
                        || armed.len() != levels.len()
                        || positive.len() != levels.len()
                        || active.len() != levels.len()
                        || levels.iter().any(|v| !v.is_finite() || *v < 0.0)
                    {
                        return Err(PyValueError::new_err("Invalid octave divider snapshot"));
                    }
                    for (channel, state) in octave.states.iter_mut().enumerate() {
                        *state = OctaveState {
                            level: levels[channel],
                            armed: armed[channel],
                            positive: positive[channel],
                            active: active[channel],
                        };
                    }
                }
                20 => {
                    let state = field(value, "bitcrusher")?;
                    let state = state.cast::<PyDict>()?;
                    let crusher = snapshot.bitcrushers[node]
                        .as_mut()
                        .expect("prepared bitcrusher");
                    let held: Vec<f64> = field(state, "held")?.extract()?;
                    let remaining: usize = field(state, "remaining")?.extract()?;
                    if held.len() != crusher.held.len()
                        || held.iter().any(|v| !v.is_finite() || v.abs() > 1.0)
                        || remaining > 65535
                    {
                        return Err(PyValueError::new_err("Invalid bitcrusher snapshot"));
                    }
                    crusher.held = held;
                    crusher.remaining = remaining;
                }
                19 => {
                    let state = field(value, "convolution")?;
                    let state = state.cast::<PyDict>()?;
                    let convolution = snapshot.convolutions[node]
                        .as_mut()
                        .expect("prepared convolution");
                    restore_rows(
                        convolution.input.view_mut(),
                        field(state, "input_block")?.extract()?,
                    )?;
                    restore_rows(
                        convolution.output.view_mut(),
                        field(state, "output_block")?.extract()?,
                    )?;
                    restore_rows(
                        convolution.overlap.view_mut(),
                        field(state, "overlap")?.extract()?,
                    )?;
                    for (name, imaginary) in [("spectra_real", false), ("spectra_imag", true)] {
                        let cube: Vec<Vec<Vec<f64>>> = field(state, name)?.extract()?;
                        let (parts, inputs, bins) = convolution.spectra.dim();
                        if cube.len() != parts
                            || cube.iter().any(|m| {
                                m.len() != inputs
                                    || m.iter().any(|r| {
                                        r.len() != bins
                                            || r.iter().any(|v| !v.is_finite())
                                            || (imaginary && (r[0] != 0.0 || r[bins - 1] != 0.0))
                                    })
                            })
                        {
                            return Err(PyValueError::new_err(
                                "Invalid convolution spectrum history",
                            ));
                        }
                        for ((p, i, b), value) in convolution.spectra.indexed_iter_mut() {
                            if imaginary {
                                value.im = cube[p][i][b];
                            } else {
                                value.re = cube[p][i][b];
                            }
                        }
                    }
                    convolution.fill = field(state, "fill")?.extract()?;
                    convolution.slot = field(state, "slot")?.extract()?;
                    convolution.input_ended = field(state, "input_ended")?.extract()?;
                    convolution.tail_remaining = field(state, "tail_remaining")?.extract()?;
                    if convolution.fill >= convolution.partition
                        || convolution.slot >= convolution.spectra.dim().0
                        || convolution.tail_remaining > convolution.tail_frames
                        || (!convolution.input_ended && convolution.tail_remaining != 0)
                    {
                        return Err(PyValueError::new_err("Invalid convolution partition clock"));
                    }
                }
                18 => {
                    let state = field(value, "resonant_delay")?;
                    let state = state.cast::<PyDict>()?;
                    let resonant = snapshot.resonants[node]
                        .as_mut()
                        .expect("prepared resonant delay");
                    restore_rows(
                        resonant.history.view_mut(),
                        field(state, "history")?.extract()?,
                    )?;
                    resonant.write = field(state, "write")?.extract()?;
                    if resonant.write >= resonant.history.nrows() {
                        return Err(PyValueError::new_err("Invalid resonant history clock"));
                    }
                    for (name, filter) in [
                        ("tuning", &mut resonant.tuning),
                        ("damping", &mut resonant.damping),
                    ] {
                        let values = field(state, name)?;
                        let memory: Vec<f64> =
                            field(values.cast::<PyDict>()?, "memory")?.extract()?;
                        if memory.len() != filter.memory.len()
                            || memory.iter().any(|v| !v.is_finite())
                        {
                            return Err(PyValueError::new_err("Invalid resonant filter memory"));
                        }
                        filter.memory = memory;
                    }
                    resonant.non_silent = resonant
                        .history
                        .iter()
                        .filter(|v| v.abs() >= self.tail_thresholds[node])
                        .count();
                }
                2 | 25 => {
                    if *kind == 25 {
                        let reduction: f64 = field(value, "reduction_db")?.extract()?;
                        if !reduction.is_finite() || reduction > 0.0 {
                            return Err(PyValueError::new_err(
                                "Invalid dynamic EQ reduction snapshot",
                            ));
                        }
                        snapshot.reductions[node] = reduction;
                    }
                    let values: Vec<Bound<'_, PyDict>> =
                        field(value, "filter_states")?.extract()?;
                    let stages = self
                        .filter_rows
                        .iter()
                        .enumerate()
                        .filter(|(_, filter)| filter.node == node)
                        .map(|(index, _)| index)
                        .collect::<Vec<_>>();
                    if values.len() != stages.len() {
                        return Err(PyValueError::new_err("Invalid native filter snapshot"));
                    }
                    for (value, stage) in values.iter().zip(stages) {
                        let mut integrators = snapshot.filter_states.index_axis_mut(Axis(0), stage);
                        restore_rows(
                            integrators.slice_axis_mut(Axis(0), Slice::from(..channels)),
                            field(value, "integrators")?.extract()?,
                        )?;
                    }
                }
                3 => {
                    let value = field(value, "granulator")?;
                    let value = value.cast::<PyDict>()?;
                    let granular = snapshot.granulators[node]
                        .as_mut()
                        .expect("prepared granulator");
                    let history: Vec<Vec<f64>> = field(value, "history")?.extract()?;
                    let frozen_history: Vec<Vec<f64>> =
                        field(value, "frozen_history")?.extract()?;
                    granular.history_len = history.len();
                    granular.history_start = field(value, "history_start")?.extract()?;
                    granular.frozen_start = field(value, "frozen_start")?.extract()?;
                    granular.frozen = field(value, "frozen")?.extract()?;
                    granular.phase = field(value, "phase")?.extract()?;
                    granular.counter = field(value, "launch_counter")?.extract()?;
                    if granular.history_len > granular.history.nrows()
                        || !granular.phase.is_finite()
                        || !(0.0..1.0).contains(&granular.phase)
                        || (granular.frozen
                            && (frozen_history != history
                                || granular.frozen_start != granular.history_start))
                    {
                        return Err(PyValueError::new_err("Invalid native granular history"));
                    }
                    restore_rows(
                        granular
                            .history
                            .slice_axis_mut(Axis(0), Slice::from(..granular.history_len)),
                        history,
                    )?;
                    granular.history_write = granular.history_len % granular.history.nrows();
                    granular.frame = frame;
                    let grains: Vec<Bound<'_, PyDict>> = field(value, "grains")?.extract()?;
                    if grains.len() > granular.grains.len() {
                        return Err(PyValueError::new_err(
                            "Native granular snapshot exceeds its grain capacity",
                        ));
                    }
                    for grain in &mut granular.grains {
                        grain.active = false;
                    }
                    granular.active_count = grains.len();
                    for (index, value) in grains.iter().enumerate() {
                        let grain = &mut granular.grains[index];
                        let samples: Vec<Vec<f64>> = field(value, "samples")?.extract()?;
                        grain.len = samples.len();
                        grain.index = field(value, "index")?.extract()?;
                        grain.gain = field(value, "gain")?.extract()?;
                        if grain.len < 2
                            || grain.len > grain.samples.nrows()
                            || grain.index >= grain.len
                            || !grain.gain.is_finite()
                            || grain.gain < 0.0
                        {
                            return Err(PyValueError::new_err("Invalid native granular grain"));
                        }
                        restore_rows(
                            grain
                                .samples
                                .slice_axis_mut(Axis(0), Slice::from(..grain.len)),
                            samples,
                        )?;
                        grain.active = true;
                        granular.order[index] = index;
                    }
                }
                27 => {
                    let state = field(value, "captured_buffer")?;
                    let state = state.cast::<PyDict>()?;
                    let buffer = snapshot.captured_buffers[node]
                        .as_mut()
                        .expect("prepared captured buffer");
                    restore_rows(
                        buffer.history.view_mut(),
                        field(state, "history")?.extract()?,
                    )?;
                    buffer.write = field(state, "write")?.extract()?;
                    buffer.count = field(state, "count")?.extract()?;
                    let frames = buffer.history.nrows();
                    if buffer.write >= frames || buffer.count > frames {
                        return Err(PyValueError::new_err("Invalid capture history clock"));
                    }
                    let regions: Vec<Bound<'_, PyDict>> = field(state, "regions")?.extract()?;
                    if regions.len() != 2 {
                        return Err(PyValueError::new_err("Invalid captured regions"));
                    }
                    for (region, value) in buffer.regions.iter_mut().zip(regions) {
                        restore_rows(
                            region.samples.view_mut(),
                            field(&value, "samples")?.extract()?,
                        )?;
                        region.cursor = field(&value, "cursor")?.extract()?;
                        region.active = field(&value, "active")?.extract()?;
                        region.gain = field(&value, "gain")?.extract()?;
                        region.target = field(&value, "target")?.extract()?;
                        region.step = field(&value, "step")?.extract()?;
                        region.remaining = field(&value, "remaining")?.extract()?;
                        if region.cursor > frames
                            || (region.active
                                && region.cursor
                                    >= if buffer.mode == super::captured_buffer::Mode::Stutter {
                                        frames - 64
                                    } else {
                                        frames
                                    })
                            || !(0.0..=1.0).contains(&region.gain)
                            || !matches!(region.target, 0.0 | 1.0)
                            || !region.step.is_finite()
                            || region.remaining > 64
                        {
                            return Err(PyValueError::new_err("Invalid captured reader snapshot"));
                        }
                    }
                    let pending: Vec<Bound<'_, PyDict>> = field(state, "pending")?.extract()?;
                    if pending.len() > buffer.capacity {
                        return Err(PyValueError::new_err("Captured command capacity exceeded"));
                    }
                    buffer.pending.clear();
                    let mut previous = frame;
                    for value in pending {
                        let at: usize = field(&value, "frame")?.extract()?;
                        if at < previous {
                            return Err(PyValueError::new_err("Invalid capture command ordering"));
                        }
                        previous = at;
                        buffer.pending.push_back(super::captured_buffer::Command {
                            frame: at,
                            release: field(&value, "release")?.extract()?,
                        });
                    }
                }
                28 => {
                    let state = field(value, "looper")?;
                    let state = state.cast::<PyDict>()?;
                    let buffer = snapshot.loopers[node].as_mut().expect("prepared looper");
                    let invalid = || PyValueError::new_err("Invalid looper snapshot");
                    restore_rows(
                        buffer.samples.view_mut(),
                        field(state, "samples")?.extract()?,
                    )?;
                    buffer.mode = match field(state, "mode")?.extract::<String>()?.as_str() {
                        "idle" => looper::Mode::Idle,
                        "recording" => looper::Mode::Recording,
                        "playing" => looper::Mode::Playing,
                        _ => return Err(invalid()),
                    };
                    buffer.length = field(state, "length")?.extract()?;
                    buffer.cursor = field(state, "cursor")?.extract()?;
                    if buffer.length > buffer.samples.nrows()
                        || if buffer.mode == looper::Mode::Playing {
                            buffer.cursor >= buffer.length
                        } else {
                            buffer.cursor != 0
                        }
                    {
                        return Err(invalid());
                    }
                    let pending: Vec<Bound<'_, PyDict>> = field(state, "pending")?.extract()?;
                    if pending.len() > buffer.capacity {
                        return Err(invalid());
                    }
                    buffer.pending.clear();
                    let mut previous = frame;
                    for value in pending {
                        let at: usize = field(&value, "frame")?.extract()?;
                        let command = match field(&value, "command")?.extract::<String>()?.as_str()
                        {
                            "record" => LooperCommand::Record,
                            "play" => LooperCommand::Play,
                            "stop" => LooperCommand::Stop,
                            _ => return Err(invalid()),
                        };
                        if at < previous {
                            return Err(invalid());
                        }
                        previous = at;
                        buffer
                            .pending
                            .push_back(looper::ScheduledCommand { frame: at, command });
                    }
                }
                29 => {
                    let state = field(value, "spectral_freeze")?;
                    let state = state.cast::<PyDict>()?;
                    let freeze = snapshot.spectral_freezes[node]
                        .as_mut()
                        .expect("prepared spectral freeze");
                    import_spectral_transform(&mut freeze.transform, state, frame)?;
                    for (name, matrix) in [
                        ("previous_phase", &mut freeze.previous_phase),
                        ("previous_magnitude", &mut freeze.previous_magnitude),
                        ("held_phase", &mut freeze.held_phase),
                        ("held_magnitude", &mut freeze.held_magnitude),
                        ("phase_step", &mut freeze.phase_step),
                    ] {
                        restore_rows(matrix.view_mut(), field(state, name)?.extract()?)?;
                    }
                    freeze.frozen = field(state, "frozen")?.extract()?;
                    if freeze
                        .previous_magnitude
                        .iter()
                        .chain(freeze.held_magnitude.iter())
                        .any(|value| *value < 0.0)
                    {
                        return Err(PyValueError::new_err("Invalid spectral freeze snapshot"));
                    }
                }
                42 => {
                    let state = field(value, "spectral_morph")?;
                    let state = state.cast::<PyDict>()?;
                    let morph = snapshot.spectral_morphs[node]
                        .as_mut()
                        .expect("prepared spectral morph");
                    import_spectral_transform(&mut morph.transform, state, frame)?;
                    restore_rows(
                        morph.modulator.view_mut(),
                        field(state, "modulator")?.extract()?,
                    )?;
                    morph.modulator_end_frame = field(state, "modulator_end_frame")?.extract()?;
                    if morph.modulator_end_frame.is_some_and(|end| end >= frame) {
                        return Err(PyValueError::new_err("Invalid spectral morph snapshot"));
                    }
                }
                43 => {
                    let state = field(value, "click_reducer")?;
                    let state = state.cast::<PyDict>()?;
                    let repair = snapshot.click_reducers[node]
                        .as_mut()
                        .expect("prepared click reducer");
                    let previous: Vec<f64> = field(state, "previous")?.extract()?;
                    let center: Vec<f64> = field(state, "center")?.extract()?;
                    let available: usize = field(state, "available")?.extract()?;
                    if previous.len() != repair.previous.len()
                        || center.len() != repair.center.len()
                        || available > 2
                        || previous.iter().chain(&center).any(|v| !v.is_finite())
                    {
                        return Err(PyValueError::new_err("Invalid click reducer snapshot"));
                    }
                    repair.previous = previous;
                    repair.center = center;
                    repair.available = available;
                }
                44 => {
                    let state = field(value, "spectral_denoiser")?;
                    let state = state.cast::<PyDict>()?;
                    let repair = snapshot.spectral_denoisers[node]
                        .as_mut()
                        .expect("prepared spectral denoiser");
                    import_spectral_transform(&mut repair.transform, state, frame)?;
                }
                45 => {
                    let state = field(value, "pitch_tracker")?;
                    let state = state.cast::<PyDict>()?;
                    let tracker = snapshot.pitch_trackers[node]
                        .as_mut()
                        .expect("prepared pitch tracker");
                    let history: Vec<f64> = field(state, "history")?.extract()?;
                    let write: usize = field(state, "write")?.extract()?;
                    let samples_in_group: usize = field(state, "samples_in_group")?.extract()?;
                    let group_value: f64 = field(state, "group_value")?.extract()?;
                    let valid_groups: usize = field(state, "valid_groups")?.extract()?;
                    let level: f64 = field(state, "level")?.extract()?;
                    if history.len() != pitch_tracker::WINDOW
                        || history.iter().any(|v| !v.is_finite())
                        || write >= pitch_tracker::WINDOW
                        || !tracker.partial_group_is_valid(samples_in_group)
                        || !group_value.is_finite()
                        || valid_groups > pitch_tracker::WINDOW
                        || !(0.0..=1.0).contains(&level)
                    {
                        return Err(PyValueError::new_err("Invalid pitch tracker snapshot"));
                    }
                    tracker.history = history;
                    tracker.write = write;
                    tracker.samples_in_group = samples_in_group;
                    tracker.group_value = group_value;
                    tracker.valid_groups = valid_groups;
                    tracker.level = level;
                }
                40 => {
                    let state = field(value, "spectral_blur")?;
                    let state = state.cast::<PyDict>()?;
                    let blur = snapshot.spectral_blurs[node]
                        .as_mut()
                        .expect("prepared spectral blur");
                    import_spectral_transform(&mut blur.transform, state, frame)?;
                    let history: Vec<Vec<Vec<f64>>> = field(state, "magnitudes")?.extract()?;
                    if history.len() != blur.magnitudes.shape()[0]
                        || history.iter().flatten().flatten().any(|value| *value < 0.0)
                    {
                        return Err(PyValueError::new_err("Invalid spectral blur snapshot"));
                    }
                    for (destination, source) in blur.magnitudes.axis_iter_mut(Axis(0)).zip(history)
                    {
                        restore_rows(destination, source)?;
                    }
                }
                41 => {
                    let state = field(value, "spectral_delay")?;
                    let state = state.cast::<PyDict>()?;
                    let delay = snapshot.spectral_delays[node]
                        .as_mut()
                        .expect("prepared spectral delay");
                    import_spectral_transform(&mut delay.transform, state, frame)?;
                    let values: Vec<Vec<Vec<Vec<[f64; 2]>>>> =
                        field(state, "delayed")?.extract()?;
                    if values.len() != delay.bands.len() {
                        return Err(PyValueError::new_err("Invalid spectral delay snapshot"));
                    }
                    let mut active: usize = 0;
                    for (band, values) in delay.bands.iter_mut().zip(values) {
                        let shape = band.history.shape();
                        if values.len() != shape[0]
                            || values.iter().any(|hop| {
                                hop.len() != shape[1] || hop.iter().any(|bin| bin.len() != shape[2])
                            })
                        {
                            return Err(PyValueError::new_err("Invalid spectral delay history"));
                        }
                        for (slot, [re, im]) in band
                            .history
                            .iter_mut()
                            .zip(values.into_iter().flatten().flatten())
                        {
                            let sample = Complex::new(re, im);
                            let nonzero = re != 0.0 || im != 0.0;
                            if !re.is_finite()
                                || !im.is_finite()
                                || (nonzero && sample.norm() < SPECTRAL_DELAY_MAGNITUDE_FLOOR)
                            {
                                return Err(PyValueError::new_err(
                                    "Invalid spectral delay coefficient",
                                ));
                            }
                            *slot = sample;
                            active += usize::from(nonzero);
                        }
                    }
                    if active != field(state, "active_bins")?.extract::<usize>()? {
                        return Err(PyValueError::new_err(
                            "Invalid spectral delay active-bin count",
                        ));
                    }
                    delay.active_bins = active;
                }
                26 => {
                    let state = field(value, "frequency_shifter")?;
                    let state = state.cast::<PyDict>()?;
                    let shifter = snapshot.frequency_shifters[node]
                        .as_mut()
                        .expect("prepared frequency shifter");
                    restore_rows(
                        shifter.history.view_mut(),
                        field(state, "history")?.extract()?,
                    )?;
                    shifter.write = field(state, "write")?.extract()?;
                    shifter.phase = field(state, "phase")?.extract()?;
                    shifter.remaining = field(state, "remaining")?.extract()?;
                    if shifter.write >= shifter.history.nrows()
                        || !(0.0..1.0).contains(&shifter.phase)
                        || shifter.remaining > TAIL_FRAMES
                    {
                        return Err(PyValueError::new_err("Invalid frequency shifter clock"));
                    }
                }
                4 => {
                    let state = field(value, "waveshaper")?;
                    let state = state.cast::<PyDict>()?;
                    let shaper = snapshot.waveshapers[node]
                        .as_mut()
                        .expect("prepared waveshaper");
                    let histories: Vec<Vec<Vec<f64>>> = field(state, "histories")?.extract()?;
                    if histories.len() != 4 {
                        return Err(PyValueError::new_err("Invalid waveshaper histories"));
                    }
                    for (target, history) in shaper.histories.iter_mut().zip(histories) {
                        restore_rows(target.view_mut(), history)?;
                    }
                    restore_rows(
                        shaper.dry_history.view_mut(),
                        field(state, "dry_history")?.extract()?,
                    )?;
                    shaper.writes = field(state, "writes")?.extract()?;
                    shaper.dry_write = field(state, "dry_write")?.extract()?;
                    shaper.remaining = field(state, "remaining")?.extract()?;
                    if shaper
                        .writes
                        .iter()
                        .any(|write| *write >= shaper.histories[0].nrows())
                        || shaper.dry_write >= shaper.dry_history.nrows()
                        || shaper.remaining > 96
                    {
                        return Err(PyValueError::new_err("Invalid waveshaper clock"));
                    }
                }
                30 => {
                    let rectifier = snapshot.rectifiers[node]
                        .as_mut()
                        .expect("prepared rectifier");
                    restore_rows(
                        rectifier.states.view_mut(),
                        field(value, "rectifier")?.extract()?,
                    )?;
                }
                32 => {
                    let phase = field(value, "auto_pan_phase")?.extract::<f64>()? as f32;
                    if !(0.0..1.0).contains(&phase) {
                        return Err(PyValueError::new_err("Invalid auto-pan snapshot phase"));
                    }
                    snapshot.auto_pans[node]
                        .as_mut()
                        .expect("prepared auto-pan")
                        .phase = phase;
                }
                33 => {
                    let limiter = snapshot.peak_follower_limiters[node]
                        .as_mut()
                        .expect("prepared peak follower limiter");
                    restore_rows(
                        limiter.states.view_mut(),
                        field(value, "peak_follower_limiter")?.extract()?,
                    )?;
                }
                34 => {
                    let gate = snapshot.oversampled_gates[node]
                        .as_mut()
                        .expect("prepared oversampled gate");
                    restore_rows(
                        gate.states.view_mut(),
                        field(value, "oversampled_gate")?.extract()?,
                    )?;
                    if gate.states.rows().into_iter().any(|row| {
                        !matches!(row[29], 0.0 | 1.0)
                            || row[30].fract() != 0.0
                            || !(0.0..=f64::from(i32::MAX)).contains(&row[30])
                    }) {
                        return Err(PyValueError::new_err("Invalid oversampled gate snapshot"));
                    }
                }
                35 => {
                    let compressor = snapshot.oversampled_compressors[node]
                        .as_mut()
                        .expect("prepared oversampled compressor");
                    restore_rows(
                        compressor.states.view_mut(),
                        field(value, "oversampled_compressor")?.extract()?,
                    )?;
                }
                39 => {
                    let bank = snapshot.modal_banks[node]
                        .as_mut()
                        .expect("prepared modal bank");
                    restore_rows(
                        bank.states.view_mut(),
                        field(value, "modal_bank")?.extract()?,
                    )?;
                }
                36 => {
                    let strings = snapshot.sympathetic_strings[node]
                        .as_mut()
                        .expect("prepared sympathetic strings");
                    restore_rows(
                        strings.states.view_mut(),
                        field(value, "sympathetic_strings")?.extract()?,
                    )?;
                }
                37 => {
                    let distortion = snapshot.hysteresis_distortions[node]
                        .as_mut()
                        .expect("prepared hysteresis distortion");
                    restore_rows(
                        distortion.states.view_mut(),
                        field(value, "hysteresis_distortion")?.extract()?,
                    )?;
                }
                38 => {
                    let plate = snapshot.plate_reverbs[node]
                        .as_mut()
                        .expect("prepared plate reverb");
                    plate.import_state(field(value, "plate_reverb")?.extract()?)?;
                }
                31 => {
                    let lofi = snapshot.lofi[node].as_mut().expect("prepared LoFi");
                    restore_rows(lofi.states.view_mut(), field(value, "lofi")?.extract()?)?;
                    if lofi
                        .states
                        .column(28)
                        .iter()
                        .any(|v| !(0.0..1.0).contains(v))
                    {
                        return Err(PyValueError::new_err("Invalid LoFi clock phase"));
                    }
                }
                5 | 8 | 17 => {
                    let network = if *kind == 8 {
                        Some(field(value, "reverb")?)
                    } else {
                        None
                    };
                    let value = if let Some(network) = &network {
                        field(network.cast::<PyDict>()?, "predelay")?
                    } else {
                        field(value, "tap_delay")?
                    };
                    let value = value.cast::<PyDict>()?;
                    let delay = snapshot.tap_delays[node]
                        .as_mut()
                        .expect("prepared tap delay");
                    if matches!(*kind, 5 | 17) {
                        let state = field(value, "damping")?;
                        match (&mut delay.damping, state.is_none()) {
                            (Some(damping), false) => {
                                let memory: Vec<f64> =
                                    field(state.cast::<PyDict>()?, "memory")?.extract()?;
                                if memory.len() != damping.memory.len()
                                    || memory.iter().any(|v| !v.is_finite())
                                {
                                    return Err(PyValueError::new_err(
                                        "Invalid tap damping memory",
                                    ));
                                }
                                damping.memory = memory;
                            }
                            (None, true) => {}
                            _ => {
                                return Err(PyValueError::new_err(
                                    "Tap damping preparation differs from snapshot",
                                ));
                            }
                        }
                    }
                    restore_rows(
                        delay.history.view_mut(),
                        field(value, "history")?.extract()?,
                    )?;
                    delay.write = field(value, "write")?.extract()?;
                    delay.current = field(value, "current")?.extract()?;
                    let heads: Vec<Bound<'_, PyDict>> = field(value, "heads")?.extract()?;
                    if delay.write >= delay.history.nrows()
                        || delay.current >= delay.heads.len()
                        || heads.len() != delay.heads.len()
                    {
                        return Err(PyValueError::new_err("Invalid native tap snapshot"));
                    }
                    for (head, value) in delay.heads.iter_mut().zip(&heads) {
                        *head = ReadHead {
                            delay: field(value, "delay_frames")?.extract()?,
                            gain: field(value, "gain")?.extract()?,
                            step: field(value, "step")?.extract()?,
                            remaining: field(value, "remaining")?.extract()?,
                            active: field(value, "active")?.extract()?,
                        };
                        if !head.delay.is_finite()
                            || head.delay < if *kind == 8 { 0.0 } else { 1.0 }
                            || head.delay
                                > if *kind == 8 {
                                    self.parameters[[node, 6]] * self.rate
                                } else {
                                    delay.history.nrows() as f64
                                }
                            || !head.gain.is_finite()
                            || !(0.0..=1.0).contains(&head.gain)
                            || !head.step.is_finite()
                            || head.step < 0.0
                            || head.remaining > delay.fade_frames
                        {
                            return Err(PyValueError::new_err("Invalid native tap read head"));
                        }
                    }
                    if !delay.heads[delay.current].active {
                        return Err(PyValueError::new_err("Invalid native tap destination"));
                    }
                    delay.non_silent = delay
                        .history
                        .iter()
                        .filter(|value| value.abs() >= self.tail_thresholds[node])
                        .count();
                    if let Some(network) = network {
                        let network = network.cast::<PyDict>()?;
                        let reverb = snapshot.reverbs[node].as_mut().expect("prepared reverb");
                        let lines: Vec<Vec<f64>> = field(network, "lines")?.extract()?;
                        if lines.len() != 8
                            || lines.iter().zip(&reverb.lines).any(|(a, b)| {
                                a.len() != b.len() || a.iter().any(|value| !value.is_finite())
                            })
                        {
                            return Err(PyValueError::new_err(
                                "Invalid reverb delay-line snapshot",
                            ));
                        }
                        reverb.writes = field(network, "writes")?.extract()?;
                        reverb.damping = field(network, "damping")?.extract()?;
                        if reverb
                            .writes
                            .iter()
                            .zip(&lines)
                            .any(|(write, line)| *write >= line.len())
                            || reverb.damping.iter().any(|value| !value.is_finite())
                        {
                            return Err(PyValueError::new_err("Invalid reverb network snapshot"));
                        }
                        reverb.non_silent = lines
                            .iter()
                            .flatten()
                            .filter(|value| value.abs() >= self.tail_thresholds[node])
                            .count();
                        let count: usize = field(network, "non_silent")?.extract()?;
                        if count != reverb.non_silent + delay.non_silent {
                            return Err(PyValueError::new_err("Invalid reverb tail count"));
                        }
                        reverb.lines = lines;
                    }
                }
                6 => {
                    let value = field(value, "modulated_delay")?;
                    let value = value.cast::<PyDict>()?;
                    let delay = snapshot.modulated_delays[node]
                        .as_mut()
                        .expect("prepared modulated delay");
                    restore_rows(
                        delay.history.view_mut(),
                        field(value, "history")?.extract()?,
                    )?;
                    delay.write = field(value, "write")?.extract()?;
                    delay.phase = field(value, "phase")?.extract()?;
                    if delay.write >= delay.history.nrows()
                        || !delay.phase.is_finite()
                        || !(0.0..1.0).contains(&delay.phase)
                    {
                        return Err(PyValueError::new_err(
                            "Invalid native modulated delay snapshot",
                        ));
                    }
                    delay.non_silent = delay
                        .history
                        .iter()
                        .filter(|value| value.abs() >= self.tail_thresholds[node])
                        .count();
                }
                7 => {
                    let reduction: f64 = field(value, "reduction_db")?.extract()?;
                    if !reduction.is_finite() || reduction > 0.0 {
                        return Err(PyValueError::new_err("Invalid native compressor snapshot"));
                    }
                    snapshot.reductions[node] = reduction;
                }
                9 => {
                    let state = field(value, "phaser")?;
                    let state = state.cast::<PyDict>()?;
                    let phaser = snapshot.phasers[node].as_mut().expect("prepared phaser");
                    restore_rows(phaser.stages.view_mut(), field(state, "stages")?.extract()?)?;
                    let feedback: Vec<f64> = field(state, "feedback")?.extract()?;
                    if feedback.len() != channels || feedback.iter().any(|value| !value.is_finite())
                    {
                        return Err(PyValueError::new_err("Invalid phaser feedback snapshot"));
                    }
                    phaser.feedback = feedback;
                }
                10 => {
                    let state = field(value, "highpass")?;
                    let state = state.cast::<PyDict>()?;
                    let memory: Vec<f64> = field(state, "memory")?.extract()?;
                    if memory.len() != channels || memory.iter().any(|value| !value.is_finite()) {
                        return Err(PyValueError::new_err("Invalid highpass memory snapshot"));
                    }
                    snapshot.highpasses[node]
                        .as_mut()
                        .expect("prepared highpass")
                        .memory = memory;
                }
                15 => {
                    let value = field(value, "gate")?;
                    let value = value.cast::<PyDict>()?;
                    let gain: f64 = field(value, "gain")?.extract()?;
                    let opened: bool = field(value, "opened")?.extract()?;
                    let elapsed: i64 = field(value, "elapsed")?.extract()?;
                    if !(0.0..=1.0).contains(&gain) || elapsed < 0 {
                        return Err(PyValueError::new_err("Invalid gate snapshot"));
                    }
                    snapshot.gates[node] = Some(super::GateState {
                        gain,
                        opened,
                        elapsed,
                    });
                }
                16 => {
                    let gain: f64 = field(value, "expansion_gain")?.extract()?;
                    if !(0.0..=1.0).contains(&gain) {
                        return Err(PyValueError::new_err("Invalid expander snapshot"));
                    }
                    snapshot.expansion_gains[node] = gain;
                }
                12 => {
                    let state = field(value, "mixer")?;
                    let state = state.cast::<PyDict>()?;
                    let fades: Vec<Bound<'_, PyDict>> = field(state, "fades")?.extract()?;
                    let mixer = snapshot.mixers[node].as_mut().expect("prepared mixer");
                    if fades.len() != mixer.fades.len() {
                        return Err(PyValueError::new_err("Invalid mixer fade snapshot"));
                    }
                    for (fade, value) in mixer.fades.iter_mut().zip(&fades) {
                        let current: f64 = field(value, "value")?.extract()?;
                        let target: f64 = field(value, "target")?.extract()?;
                        let step: f64 = field(value, "step")?.extract()?;
                        let remaining: usize = field(value, "remaining")?.extract()?;
                        if !(0.0..=1.0).contains(&current)
                            || !matches!(target, 0.0 | 1.0)
                            || !step.is_finite()
                            || remaining > mixer.fade_frames.get()
                        {
                            return Err(PyValueError::new_err("Invalid mixer fade state"));
                        }
                        *fade = SelectorFade {
                            value: current,
                            target,
                            step,
                            remaining,
                        };
                    }
                }
                _ => {}
            }
        }
        for (node, value) in values.iter().enumerate() {
            let bases = field(value, "base_delays")?;
            let bases = bases.cast::<PyDict>()?;
            let routes = field(value, "route_delays")?;
            let routes = routes.cast::<PyDict>()?;
            let mut base_count = 0;
            let mut route_count = 0;
            for target in &mut snapshot.controls.targets {
                if target.node != node {
                    continue;
                }
                if let Some(delay) = &mut target.base {
                    restore_control_delay(delay, &field(bases, &target.parameter.to_string())?)?;
                    base_count += 1;
                }
            }
            for route in &mut snapshot.controls.routes {
                if snapshot.controls.targets[route.target].node != node {
                    continue;
                }
                if let Some(delay) = &mut route.delay {
                    restore_control_delay(delay, &field(routes, &route.name)?)?;
                    route_count += 1;
                }
            }
            if bases.len() != base_count || routes.len() != route_count {
                return Err(PyValueError::new_err(
                    "Invalid effect modulation delay layout",
                ));
            }
            let level: f64 = field(value, "follower_level")?.extract()?;
            if !level.is_finite() || level < 0.0 {
                return Err(PyValueError::new_err("Invalid follower level"));
            }
            snapshot.follower_levels[node] = level;
            let held = match value.get_item("held_follower_level")? {
                Some(level) => level.extract::<Option<f64>>()?,
                None => None,
            };
            let kind = self.kinds[node];
            if held.is_some_and(|level| {
                !matches!(kind, 14 | 45)
                    || self.parameters.get((node, 6)) != Some(&1.0)
                    || !level.is_finite()
                    || level < 0.0
                    || (kind == 45 && level > 1.0)
            }) {
                return Err(PyValueError::new_err("Invalid held follower level"));
            }
            snapshot.held_follower_levels[node] = held;
        }
        self.restore(&snapshot)
    }
}

fn export_spectral_transform<'py>(
    py: Python<'py>,
    transform: &SpectralTransform,
) -> PyResult<Bound<'py, PyDict>> {
    let state = PyDict::new(py);
    state.set_item("history", rows(transform.history.view()))?;
    state.set_item("overlap", rows(transform.overlap.view()))?;
    state.set_item("end_frame", transform.end_frame)?;
    state.set_item("tail_until", transform.tail_until)?;
    Ok(state)
}

fn import_spectral_transform(
    transform: &mut SpectralTransform,
    state: &Bound<'_, PyDict>,
    frame: usize,
) -> PyResult<()> {
    restore_rows(
        transform.history.view_mut(),
        field(state, "history")?.extract()?,
    )?;
    restore_rows(
        transform.overlap.view_mut(),
        field(state, "overlap")?.extract()?,
    )?;
    transform.end_frame = field(state, "end_frame")?.extract()?;
    transform.tail_until = field(state, "tail_until")?.extract()?;
    if transform.end_frame.is_some_and(|end| end >= frame)
        || transform.tail_until > frame.saturating_add(SPECTRAL_FREEZE_WINDOW_FRAMES)
    {
        return Err(PyValueError::new_err("Invalid spectral transform snapshot"));
    }
    Ok(())
}

fn rows(values: ArrayView2<'_, f64>) -> Vec<Vec<f64>> {
    values.rows().into_iter().map(|row| row.to_vec()).collect()
}

fn control_delay<'py>(
    py: Python<'py>,
    delay: &super::controls::Delay,
) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new(py);
    value.set_item("history", &delay.history)?;
    value.set_item("write", delay.write)?;
    value.set_item("remaining", delay.remaining)?;
    Ok(value)
}

fn restore_control_delay(
    delay: &mut super::controls::Delay,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let value = value.cast::<PyDict>()?;
    let history: Vec<f64> = field(value, "history")?.extract()?;
    let write: usize = field(value, "write")?.extract()?;
    let remaining: usize = field(value, "remaining")?.extract()?;
    if history.len() != delay.history.len()
        || history.iter().any(|v| !v.is_finite())
        || write >= history.len()
        || remaining > history.len()
    {
        return Err(PyValueError::new_err(
            "Invalid effect modulation delay state",
        ));
    }
    delay.history = history;
    delay.write = write;
    delay.remaining = remaining;
    Ok(())
}

fn restore_rows(mut target: ArrayViewMut2<'_, f64>, values: Vec<Vec<f64>>) -> PyResult<()> {
    if values.len() != target.nrows()
        || values
            .iter()
            .any(|row| row.len() != target.ncols() || row.iter().any(|value| !value.is_finite()))
    {
        return Err(PyValueError::new_err(
            "Invalid native effect snapshot matrix",
        ));
    }
    for ((row, column), value) in target.indexed_iter_mut() {
        *value = values[row][column];
    }
    Ok(())
}

fn field<'py>(value: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    value
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err("Missing native effect snapshot field"))
}

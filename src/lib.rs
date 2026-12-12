#![cfg_attr(not(feature = "allocation-audit"), forbid(unsafe_code))]

mod amplitude;
mod arrangement;
mod band_limited;
mod compressor;
mod control;
mod effects;
mod error;
mod fft;
mod filters;
mod fm;
mod granular;
#[cfg(feature = "allocation-audit")]
mod heap_audit;
mod lfo;
mod live;
mod modal;
mod modular;
mod modulation;
mod noise;
mod performance;
mod queue;
mod runtime;
mod sampler;
mod score_library;
mod spectral_voice;
mod synthesis;
mod waveguide;
mod yamaha;

use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::f64::consts::TAU;
use ufor::envelfo::Waveform;
use ufor::envelope::curve_progress;
use ufor::oscillator::{advance_phase, sample_at_angle};

type RenderedBlock<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray3<f64>>,
);

fn oscillator_waveform(code: u8) -> Option<Waveform> {
    match code {
        0 => Some(Waveform::Sine),
        1 => Some(Waveform::Square),
        2 => Some(Waveform::Triangle),
        3 => Some(Waveform::Parabolic),
        _ => None,
    }
}

fn envelope_spans(envelope: PyReadonlyArray2<'_, f64>, count: usize) -> PyResult<Vec<f64>> {
    if envelope.shape()[1] != 8 || !envelope.is_c_contiguous() {
        return Err(PyValueError::new_err("Invalid native envelope layout"));
    }
    let spans = envelope.as_slice()?.to_vec();
    for span in spans.chunks_exact(8) {
        let (first, last) = (span[0], span[1]);
        if !first.is_finite()
            || !last.is_finite()
            || first < 0.0
            || last < first
            || last > count as f64
            || first != first.floor()
            || last != last.floor()
            || !span[7].is_finite()
            || !span[5].is_finite()
            || span[5] == 0.0
        {
            return Err(PyValueError::new_err("Invalid native envelope span"));
        }
    }
    Ok(spans)
}

fn envelope_amplitudes(spans: &[f64], count: usize) -> Vec<f64> {
    let mut amplitude = vec![0.0; count];
    for span in spans.chunks_exact(8) {
        for (i, value) in amplitude
            .iter_mut()
            .enumerate()
            .take(span[1] as usize)
            .skip(span[0] as usize)
        {
            let progress = span[4] + (i as f64 - span[6]) / span[5];
            *value = span[2] + span[3] * curve_progress(progress, span[7]);
        }
    }
    amplitude
}

#[pyfunction]
#[pyo3(signature = (waveform, duty, rate, prepared_gain, frequencies, states, gains, envelope, routes, frames, filters=None, filter_after_amplitude=false))]
#[allow(clippy::too_many_arguments)]
fn render<'py>(
    py: Python<'py>,
    waveform: u8,
    duty: f64,
    rate: f64,
    prepared_gain: f64,
    frequencies: PyReadonlyArray2<'py, f64>,
    states: PyReadonlyArray2<'py, f64>,
    gains: PyReadonlyArray1<'py, f64>,
    envelope: PyReadonlyArray2<'py, f64>,
    routes: PyReadonlyArray2<'py, f64>,
    frames: usize,
    filters: Option<filters::Inputs<'py>>,
    filter_after_amplitude: bool,
) -> PyResult<RenderedBlock<'py>> {
    let count = frequencies.shape()[0];
    let sources = frequencies.shape()[1];
    let channels = routes.shape()[1];
    let invalid =
        || PyValueError::new_err("Invalid native voice dimensions, layout, or oscillator settings");
    let waveform = oscillator_waveform(waveform).ok_or_else(invalid)?;
    if !duty.is_finite()
        || !(0.0..=1.0).contains(&duty)
        || !rate.is_finite()
        || rate <= 0.0
        || states.shape() != [sources, 2]
        || gains.len() != count
        || envelope.shape()[1] != 8
        || routes.shape()[0] != sources
        || frames < count
        || !frequencies.is_c_contiguous()
        || !envelope.is_c_contiguous()
        || !routes.is_c_contiguous()
    {
        return Err(invalid());
    }
    let envelope = envelope_spans(envelope, count)?;
    // Own every working buffer before releasing the GIL. No borrowed Python
    // memory or Python callbacks cross into the numerical loop.
    let frequencies = frequencies.as_slice()?.to_vec();
    let gains = gains.as_slice()?.to_vec();
    let routes = routes.as_slice()?.to_vec();
    let states = states.as_array().to_owned();
    let mut filters = filters::FilterBank::new(filters, rate, count, sources)?;
    let (output, states, filter_states) = py.detach(move || -> PyResult<_> {
        let mut states = states;
        let mut output = Array2::zeros((frames, channels));
        let amplitude = envelope_amplitudes(&envelope, count);
        let mut waves = vec![0.0; sources];
        for i in 0..count {
            for s in 0..sources {
                let angle = TAU * (states[[s, 0]] / rate);
                waves[s] = sample_at_angle(waveform, angle, duty);
                (states[[s, 0]], states[[s, 1]]) = advance_phase(
                    states[[s, 0]],
                    states[[s, 1]],
                    frequencies[i * sources + s],
                    rate,
                );
            }
            let gain = (amplitude[i] * prepared_gain) * gains[i];
            if filter_after_amplitude {
                for source in &mut waves {
                    *source *= gain;
                }
            }
            filters.process(i, &mut waves)?;
            for c in 0..channels {
                let mut mixed = 0.0;
                for s in 0..sources {
                    mixed += waves[s] * routes[s * channels + c];
                }
                output[[i, c]] = if filter_after_amplitude {
                    mixed
                } else {
                    mixed * gain
                };
            }
        }
        Ok((output, states, filters.states))
    })?;
    Ok((
        output.into_pyarray(py),
        states.into_pyarray(py),
        filter_states.into_pyarray(py),
    ))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "allocation-audit")]
    module.add_function(wrap_pyfunction!(heap_audit::take_callback_audit, module)?)?;
    #[cfg(feature = "allocation-audit")]
    module.add_function(wrap_pyfunction!(
        heap_audit::take_native_call_audit,
        module
    )?)?;
    module.add_class::<filters::PreparedFilterParameters>()?;
    module.add_class::<filters::PreparedSampleEqualizer>()?;
    module.add_class::<modulation::PreparedModulation>()?;
    module.add_class::<control::PreparedTempoMap>()?;
    module.add_function(wrap_pyfunction!(control::sample_control_ramp, module)?)?;
    module.add_function(wrap_pyfunction!(control::sample_callback_control, module)?)?;
    module.add_function(wrap_pyfunction!(control::initial_control_ramp, module)?)?;
    module.add_function(wrap_pyfunction!(control::apply_control_ramp, module)?)?;
    module.add_function(wrap_pyfunction!(filters::render_filters, module)?)?;
    module.add_function(wrap_pyfunction!(amplitude::prepare_envelope_spans, module)?)?;
    module.add_function(wrap_pyfunction!(
        amplitude::sample_modulation_envelope,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(render, module)?)?;
    module.add_function(wrap_pyfunction!(fm::render_fm, module)?)?;
    module.add_function(wrap_pyfunction!(fm::render_graph_fm, module)?)?;
    module.add_function(wrap_pyfunction!(noise::render_noise, module)?)?;
    module.add_function(wrap_pyfunction!(modal::render_modal, module)?)?;
    module.add_function(wrap_pyfunction!(granular::render_granular, module)?)?;
    module.add_function(wrap_pyfunction!(noise::sampler_noise_samples, module)?)?;
    module.add_function(wrap_pyfunction!(
        runtime::preparation::modulation::prepare_modulation,
        module
    )?)?;
    module.add_class::<live::LiveRuntime>()?;
    module.add_class::<band_limited::Wavetable>()?;
    module.add_class::<performance::PreparedMidiBindings>()?;
    module.add_class::<score_library::PreparedScoreLibrary>()?;
    module.add_class::<arrangement::ArrangementGain>()?;
    module.add_class::<performance::MidiHeldNotes>()?;
    module.add_class::<performance::MidiFileClock>()?;
    module.add_class::<performance::PreparedOscillator>()?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_tx81z_operators,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_tx81z_globals,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(performance::prepare_wt11_patch, module)?)?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_tx81z_additional_globals,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(performance::prepare_dx7_globals, module)?)?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_dx7_algorithm,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_tx81z_algorithm,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(yamaha::clock_tx81z_envelope, module)?)?;
    module.add_function(wrap_pyfunction!(yamaha::render_tx81z_envelopes, module)?)?;
    module.add_function(wrap_pyfunction!(yamaha::render_tx81z_lfo, module)?)?;
    module.add_function(wrap_pyfunction!(yamaha::render_tx81z_operators, module)?)?;
    module.add_function(wrap_pyfunction!(yamaha::render_dx7_operators, module)?)?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_dx7_operators,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_dx7_pitch_envelope,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(performance::oscillator_phase, module)?)?;
    module.add_function(wrap_pyfunction!(
        band_limited::band_limited_samples,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(performance::prepare_hold_frames, module)?)?;
    module.add_function(wrap_pyfunction!(performance::tuned_frequencies, module)?)?;
    module.add_function(wrap_pyfunction!(performance::integer_sample_rate, module)?)?;
    module.add_function(wrap_pyfunction!(performance::tuned_sample_ratios, module)?)?;
    module.add_function(wrap_pyfunction!(performance::sample_steps, module)?)?;
    module.add_function(wrap_pyfunction!(performance::maximum_sample_step, module)?)?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_sample_tuning_bounds,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        performance::prepare_channel_routes,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(performance::sample_pan_gains, module)?)?;
    module.add_function(wrap_pyfunction!(
        performance::sample_stereo_matrices,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(performance::prepare_synth_trace, module)?)?;
    module.add_class::<performance::PreparedSynthScore>()?;
    module.add_class::<effects::runtime::EffectRuntime>()?;
    module.add_class::<effects::runtime::hysteresis_distortion::HysteresisKernel>()?;
    module.add_class::<effects::runtime::plate_reverb::PlateReverb>()?;
    module.add_function(wrap_pyfunction!(
        effects::runtime::sympathetic_strings::prepare_sympathetic_strings,
        module
    )?)?;
    module.add_class::<live::LiveRuntimeSnapshot>()?;
    module.add_class::<runtime::generators::GeneratorBank>()?;
    module.add_class::<runtime::preparation::ValidatedGenerator>()?;
    module.add_class::<runtime::preparation::patch::PatchDeclarations>()?;
    module.add_class::<effects::preparation::PreparedEffectGraph>()?;
    module.add_class::<runtime::preparation::fm::PreparedFm>()?;
    module.add_class::<runtime::SynthRuntime>()?;
    module.add_class::<modular::ModularPatch>()?;
    module.add_class::<runtime::SynthRuntimeSnapshot>()?;
    module.add_class::<sampler::SampleBuffer>()?;
    module.add_function(wrap_pyfunction!(sampler::prepare_sampler, module)?)?;
    module.add_function(wrap_pyfunction!(sampler::prepare_sample_regions, module)?)?;
    module.add_class::<sampler::SamplePitchMapping>()?;
    module.add_class::<sampler::SampleCrossfades>()?;
    module.add_class::<sampler::PreparedSampleSlots>()?;
    module.add_class::<sampler::PreparedSlotPlayback>()?;
    module.add_class::<sampler::SampleTraversal>()?;
    module.add_function(wrap_pyfunction!(sampler::prepare_sampler_trace, module)?)?;
    module.add_function(wrap_pyfunction!(sampler::render_sample, module)?)?;
    module.add_function(wrap_pyfunction!(lfo::render_lfo, module)?)?;

    #[cfg(feature = "rubberband")]
    enge_rubberband::register(module)?;
    Ok(())
}

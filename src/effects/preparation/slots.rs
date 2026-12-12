//! Native DSP parameter addresses for the checked effect declarations.
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) fn parameters(processor: &Value) -> BTreeMap<String, usize> {
    let kind = processor["kind"].as_str().unwrap_or_default();
    let fields: &[(&str, usize)] = match kind {
        "gain" => &[("gain_db", 0)],
        "modal_bank" => &[("transpose_cents", 0), ("damping", 3)],
        "frequency_shifter" => &[("shift_hz", 0)],
        "crossfader" | "captured_buffer" => &[("position", 0)],
        "highpass" => &[("cutoff_hz", 0)],
        "transient_shaper" => &[("attack_gain_db", 0), ("sustain_gain_db", 3)],
        "limiter" => &[("ceiling_db", 0), ("release_seconds", 3)],
        "octave_divider" => &[
            ("threshold", 0),
            ("attack_seconds", 3),
            ("release_seconds", 4),
        ],
        "bitcrusher" => &[("bits", 0), ("hold_frames", 3)],
        "gate" => &[
            ("threshold_db", 0),
            ("hysteresis_db", 3),
            ("hold_seconds", 4),
            ("attack_seconds", 5),
            ("release_seconds", 6),
        ],
        "expander" => &[
            ("threshold_db", 0),
            ("ratio", 3),
            ("attack_seconds", 4),
            ("release_seconds", 5),
        ],
        "follower" => &[("attack_seconds", 0), ("release_seconds", 3)],
        "waveshaper" => &[("drive", 0), ("bias", 3), ("output_gain_db", 4)],
        "phaser" => &[
            ("center_hz", 0),
            ("depth_cents", 3),
            ("sweep", 4),
            ("feedback", 5),
        ],
        "compressor" => &[
            ("threshold_db", 0),
            ("ratio", 3),
            ("knee_db", 4),
            ("attack_seconds", 5),
            ("release_seconds", 6),
            ("makeup_db", 7),
        ],
        "dynamic_eq" => &[
            ("threshold_db", 0),
            ("center_hz", 3),
            ("q", 4),
            ("ratio", 5),
            ("knee_db", 6),
            ("attack_seconds", 7),
            ("release_seconds", 8),
            ("maximum_cut_db", 9),
        ],
        "reverb" => &[
            ("predelay_seconds", 0),
            ("decay_seconds", 3),
            ("damping_hz", 5),
        ],
        "granulator" => &[
            ("duration_seconds", 3),
            ("density_hz", 4),
            ("lookback_seconds", 5),
            ("playback_ratio", 6),
            ("position_jitter_seconds", 7),
            ("freeze", 9),
        ],
        "spectral_freeze" => &[("freeze", 9)],
        "spectral_morph" => &[("morph", 0)],
        "resonant_delay" => &[("decay_seconds", 3)],
        "tap_delay" | "matrix_delay" => &[("delay_seconds", 0), ("feedback", 3), ("damping_hz", 5)],
        "modulated_delay" => &[
            ("base_delay_seconds", 0),
            ("depth_seconds", 3),
            ("rate_hz", 4),
            ("feedback", 5),
        ],
        _ => &[],
    };
    let mut slots: BTreeMap<_, _> = fields
        .iter()
        .map(|&(field, slot)| (field.to_owned(), slot))
        .collect();
    match kind {
        "filter" => add_named(processor, "filters", &["cutoff_hz", "q"], &mut slots),
        "follower" | "pitch_tracker" if processor["sample_and_hold"].as_bool() == Some(true) => {
            slots.insert("hold_command".to_owned(), 5);
        }
        "equalizer" => {
            for (index, band) in processor["bands"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                if let Some(name) = band["name"].as_str() {
                    let width = if band["bandwidth_octaves"].is_null() {
                        "resonance"
                    } else {
                        "bandwidth_octaves"
                    };
                    for (field, parameter) in
                        ["frequency_hz", "gain_db", width].into_iter().enumerate()
                    {
                        slots.insert(format!("{name}-{parameter}"), 3 + 3 * index + field);
                    }
                }
            }
        }
        "mixer" => add_named(
            processor,
            "inputs",
            &["gain_db", "muted", "solo"],
            &mut slots,
        ),
        "multiband_compressor" => {
            let names = [
                "threshold_db",
                "ratio",
                "knee_db",
                "attack_seconds",
                "release_seconds",
                "makeup_db",
            ];
            for (band, name) in ["low", "mid", "high"].iter().enumerate() {
                for (index, field) in names.iter().enumerate() {
                    slots.insert(format!("{name}-{field}"), 7 + band * names.len() + index);
                }
            }
        }
        _ => {}
    }
    if !matches!(
        kind,
        "mixer" | "crossfader" | "multiband_compressor" | "matrix" | "convolution" | "follower"
    ) {
        slots.insert("mix".to_owned(), 1);
    }
    slots
}

fn add_named(
    processor: &Value,
    collection: &str,
    fields: &[&str],
    slots: &mut BTreeMap<String, usize>,
) {
    for (index, item) in processor[collection]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        if let Some(name) = item["name"].as_str() {
            for (field_index, field) in fields.iter().enumerate() {
                slots.insert(
                    format!("{name}-{field}"),
                    3 + index * fields.len() + field_index,
                );
            }
        }
    }
}

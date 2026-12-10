use pyo3::{PyResult, exceptions::PyValueError};

#[derive(Clone)]
pub(super) struct AutoPan {
    wave: usize,
    advance: f32,
    offset: f32,
    half_depth: f32,
    dry: f32,
    wet: f32,
    pub(super) phase: f32,
}

impl AutoPan {
    pub(super) fn new(
        wave: f64,
        advance: f64,
        offset: f64,
        depth: f64,
        dry: f64,
        wet: f64,
    ) -> PyResult<Self> {
        if !(0.0..=7.0).contains(&wave)
            || wave.fract() != 0.0
            || !(0.0..2_f64.powi(31)).contains(&advance)
            || [offset, depth, dry, wet]
                .iter()
                .any(|value| !(0.0..=1.0).contains(value))
        {
            return Err(PyValueError::new_err("Invalid auto-pan parameters"));
        }
        Ok(Self {
            wave: wave as usize,
            advance: advance as f32,
            offset: offset as f32,
            half_depth: depth as f32 * 0.5,
            dry: dry as f32,
            wet: wet as f32,
            phase: 0.0,
        })
    }

    pub(super) fn process(&mut self, audio: &mut [f64]) {
        let shifted = (self.phase + self.offset).fract();
        let displacement =
            self.half_depth * (wave(self.wave, self.phase) - wave(self.wave, shifted));
        audio[0] *= f64::from((1.0 - displacement) * self.wet + self.dry);
        audio[1] *= f64::from((1.0 + displacement) * self.wet + self.dry);
        self.phase = (self.phase + self.advance).fract();
    }

    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.wave == other.wave
            && self.advance == other.advance
            && self.offset == other.offset
            && self.half_depth == other.half_depth
            && self.dry == other.dry
            && self.wet == other.wet
    }
}

fn wave(wave: usize, phase: f32) -> f32 {
    match wave {
        0 => {
            let scaled = 4.0 * phase;
            if phase < 0.25 {
                scaled
            } else if phase > 0.75 {
                scaled - 4.0
            } else {
                2.0 - scaled
            }
        }
        1 => {
            let centered = phase + phase - 1.0;
            -4.0 * centered * (1.0 - centered.abs())
        }
        2 => f32::from(u8::from(phase < 0.75)),
        3 => f32::from(u8::from(phase < 0.5)),
        4 => f32::from(u8::from(phase < 0.25)),
        5 => f32::from(u8::from(phase < 0.125)),
        6 => 2.0 * phase - 1.0,
        7 => 1.0 - 2.0 * phase,
        _ => unreachable!("prepared auto-pan wave"),
    }
}

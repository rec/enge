use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use pyo3::{PyResult, exceptions::PyValueError, pyfunction};

const TAIL_THRESHOLD: f32 = 1e-12;

#[derive(Clone)]
pub(super) struct SympatheticStrings {
    coefficients: Vec<[f32; 7]>,
    pub(super) states: Array2<f64>,
    wet: f32,
}

impl SympatheticStrings {
    pub(super) fn new(count: f64, wet: f64, rate: f64) -> PyResult<Self> {
        if !(0.0..=88.0).contains(&count) || count.fract() != 0.0 || !(0.0..=1.0).contains(&wet) {
            return Err(PyValueError::new_err(
                "Invalid sympathetic strings settings",
            ));
        }
        let coefficients = if wet == 0.0 {
            Vec::new()
        } else {
            prepare_sympathetic_strings(rate, count as usize)?
        };
        Ok(Self {
            states: Array2::zeros((coefficients.len(), 4)),
            coefficients,
            wet: wet as f32,
        })
    }

    pub(super) fn same_definition(&self, other: &Self) -> bool {
        self.wet == other.wet && self.coefficients == other.coefficients
    }

    pub(super) fn process(&mut self, audio: &mut [f64], ended: bool) -> NativeResult<bool> {
        if self.coefficients.is_empty() {
            return Ok(ended);
        }
        let half_power = std::f32::consts::FRAC_1_SQRT_2;
        let excitation = (audio[1] as f32).mul_add(half_power, audio[0] as f32 * half_power);
        let mut sum = 0.0_f32;
        for (&[sine, cosine, band_gain, scale, first, second, feedback], mut state) in
            self.coefficients.iter().zip(self.states.rows_mut())
        {
            let real = state[0] as f32;
            let imaginary = state[1] as f32;
            let previous = state[2] as f32;
            let earlier = state[3] as f32;
            let next_real = feedback * cosine.mul_add(real, sine * imaginary);
            let band_sum = second.mul_add(earlier, first * previous);
            let band = (-scale).mul_add(band_sum, excitation);
            let rotated = cosine.mul_add(imaginary, -(sine * real));
            let next_imaginary = band_gain.mul_add(band, (-band_gain).mul_add(earlier, rotated));
            state[0] = f64::from(next_real);
            state[1] = f64::from(next_imaginary);
            state[2] = f64::from(band);
            state[3] = f64::from(previous);
            sum += 0.001 * next_real;
        }
        let returned = sum * self.wet;
        if !returned.is_finite() {
            return Err(NativeError::Message(
                "Non-finite sympathetic strings output",
            ));
        }
        audio[0] += f64::from(returned);
        audio[1] += f64::from(returned);
        Ok(ended
            && self
                .states
                .iter()
                .all(|v| v.abs() < f64::from(TAIL_THRESHOLD)))
    }
}

#[pyfunction]
pub(crate) fn prepare_sympathetic_strings(rate: f64, count: usize) -> PyResult<Vec<[f32; 7]>> {
    if !rate.is_finite() || rate <= 0.0 || count > 88 {
        return Err(PyValueError::new_err(
            "Invalid sympathetic strings settings",
        ));
    }
    let feedback = (-6.91 / (0.05 * rate)).exp() as f32;
    let rate = rate as f32;
    let period = 1.0 / rate;
    let squared_period = period * period;
    let position = std::f32::consts::PI / rate;
    (0..count)
        .map(|index| {
            let pitch = (440.0 * ((index as f64 + 24.0 - 69.0) / 12.0).exp2()) as f32;
            if pitch + 0.5 >= rate * 0.5 {
                return Err(PyValueError::new_err(
                    "Strings excitation band must be below Nyquist",
                ));
            }
            let (sine, cosine) = ((std::f32::consts::TAU * period) * pitch).sin_cos();
            let lower = (position * (pitch - 0.5)).tan();
            let upper = (position * (pitch + 0.5)).tan();
            let frequency = (4.0 * (rate * rate) * upper) * lower;
            let bandwidth = (2.0 * rate).mul_add(upper, -((0.5 / rate) * frequency / upper));
            let center = squared_period * frequency + 4.0;
            let width = (period + period) * bandwidth;
            let denominator = center + width;
            let band_gain = width / denominator;
            let scale = 1.0 / denominator;
            let first = (2.0 * squared_period).mul_add(frequency, -8.0);
            let second = center - width;
            let a1 = f64::from(first) * f64::from(scale);
            let a2 = f64::from(second) * f64::from(scale);
            if !(a2.abs() < 1.0 && a1.abs() < 1.0 + a2 && feedback < 1.0) {
                return Err(PyValueError::new_err(
                    "Unstable sympathetic strings coefficients",
                ));
            }
            Ok([sine, cosine, band_gain, scale, first, second, feedback])
        })
        .collect()
}

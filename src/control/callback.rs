use crate::error::{NativeError, NativeResult};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CallbackControlState {
    pub(crate) current: f32,
    pub(crate) target: f32,
    pub(crate) increment: f32,
}

impl CallbackControlState {
    pub(crate) fn new(value: f32) -> Self {
        Self {
            current: value,
            target: value,
            increment: 0.0,
        }
    }

    fn smooth(&mut self, output: &mut [f64], frames: usize) {
        if frames < 2 {
            if let Some(&last) = output.last() {
                *self = Self::new(last as f32);
            }
            return;
        }
        for group in output.chunks_mut(16) {
            let target = group[group.len() - 1] as f32;
            if target != self.target {
                self.target = target;
                self.increment = (target - self.current) / group.len().max(frames) as f32;
            }
            for value in group {
                let next = self.current + self.increment;
                self.current = if self.increment > 0.0 {
                    next.min(target)
                } else {
                    next.max(target)
                };
                *value = f64::from(self.current);
            }
        }
    }
}

pub(crate) fn map_control(points: &[f64], raw: f32) -> f32 {
    let position = raw * (points.len() - 1) as f32;
    let left = position as usize;
    let first = points[left] as f32;
    let last = points.get(left + 1).map_or(first, |&p| p as f32);
    (last - first).mul_add(position - left as f32, first)
}

/// Render ordered callback-relative events into caller-owned storage.
pub(crate) fn fill_callback_control(
    points: &[f64],
    step: f32,
    smooth_frames: usize,
    initial: f32,
    events: impl IntoIterator<Item = (usize, f32)>,
    state: &mut CallbackControlState,
    output: &mut [f64],
) -> NativeResult<()> {
    if output.is_empty() || !(0.0..=1.0).contains(&initial) {
        return Err(NativeError::Message("Invalid callback control interval"));
    }
    let inverse_step = step.recip();
    let transform = |raw| {
        let value = map_control(points, raw);
        if step > 0.0 {
            (value * inverse_step).trunc() * step
        } else {
            value
        }
    };
    let mut value = transform(initial);
    let bounds = points.iter().fold(
        (
            f64::from(state.current).min(0.0),
            f64::from(state.current).max(1.0),
        ),
        |(minimum, maximum), &point| (minimum.min(point), maximum.max(point)),
    );
    if !value.is_finite() {
        return Err(NativeError::Message(
            "Callback control step exceeds arithmetic range",
        ));
    }
    let mut cursor = 0;
    let mut previous_offset = 0;
    let mut events = events.into_iter().peekable();
    while let Some((offset, mut raw)) = events.next() {
        while let Some(&(_, last)) = events.peek().filter(|e| e.0 == offset) {
            raw = last;
            events.next();
        }
        if offset < previous_offset || offset >= output.len() || !(0.0..=1.0).contains(&raw) {
            return Err(NativeError::Message("Invalid callback control event"));
        }
        previous_offset = offset;
        let next = transform(raw);
        if !next.is_finite() {
            return Err(NativeError::Message(
                "Callback control step exceeds arithmetic range",
            ));
        }
        let length = offset - cursor;
        if offset == 0 {
            value = next;
        } else if step == 0.0 {
            let increment = (next - value) / length as f32;
            value = fill_linear_ramp(&mut output[cursor..offset], value, increment);
            cursor = offset;
        } else if (next - value).abs() < step {
            output[cursor..offset].fill(f64::from(value));
            value = next;
            cursor = offset;
        } else {
            // Pinned sfizz reuses the rounded reciprocal for quantizing the
            // value and counting steps. Division can round before truncation
            // to a different step count.
            let levels = ((next - value).abs() * inverse_step) as usize;
            if levels == 0 {
                continue;
            }
            let span = length / levels;
            if span == 0 {
                value = next;
            } else {
                for _ in 0..levels {
                    output[cursor..cursor + span].fill(f64::from(value));
                    value += if value <= next { step } else { -step };
                    cursor += span;
                }
            }
        }
    }
    output[cursor..].fill(f64::from(value));
    state.smooth(output, smooth_frames);
    // Keep the rounded target for the next callback, but do not feed a
    // floating-point overshoot into the bounded modulation route.
    for value in output {
        *value = value.clamp(bounds.0, bounds.1);
    }
    state.current = f64::from(state.current).clamp(bounds.0, bounds.1) as f32;
    Ok(())
}

fn fill_linear_ramp(output: &mut [f64], mut value: f32, increment: f32) -> f32 {
    // Pinned sfizz's optimized ramp advances four lanes through complete
    // groups of 16. The scalar tail restarts from the fused prefix endpoint.
    let prefix = output.len() / 16 * 16;
    let (groups, tail) = output.split_at_mut(prefix);
    if prefix != 0 {
        let mut lanes = [0.0, 1.0, 2.0, 3.0].map(|i| increment.mul_add(i, value));
        let advance = 4.0 * increment;
        for group in groups.chunks_exact_mut(4) {
            for (frame, lane) in group.iter_mut().zip(&mut lanes) {
                *frame = f64::from(*lane);
                *lane += advance;
            }
        }
        value = increment.mul_add(prefix as f32, value);
    }
    for frame in tail {
        *frame = f64::from(value);
        value += increment;
    }
    value
}

#[cfg(test)]
mod tests {
    use super::{CallbackControlState, fill_callback_control};

    #[test]
    fn fractional_steps_use_the_rounded_reciprocal_for_their_boundaries() {
        let mut state = CallbackControlState::new(1.0);
        let mut output = [0.0; 256];
        let step = 1.0 / 6.0;
        fill_callback_control(
            &[1.0, 0.0],
            step,
            0,
            0.0,
            [(100, 0.75)],
            &mut state,
            &mut output,
        )
        .unwrap();
        assert_eq!(output[19], 1.0);
        assert_eq!(output[20], f64::from(1.0_f32 - step));
    }

    #[test]
    fn a_rounded_step_endpoint_stays_in_the_route_domain() {
        for smoothing in [0, 96] {
            let mut state = CallbackControlState::new(1.0);
            let mut output = [0.0; 256];
            fill_callback_control(
                &[1.0, 0.0],
                1.0 / 6.0,
                smoothing,
                0.0,
                [(100, 1.0)],
                &mut state,
                &mut output,
            )
            .unwrap();
            assert!(state.target < 0.0);
            assert!(output.iter().all(|v| (0.0..=1.0).contains(v)));
            assert_eq!(output[255], 0.0);
        }
    }

    #[test]
    fn a_rounded_ramp_endpoint_retargets_the_next_callback() {
        let mut state = CallbackControlState::new(0.0);
        let mut output = [0.0; 256];
        fill_callback_control(
            &[0.0, 1.0],
            0.0,
            96,
            0.0,
            [(179, 1.0)],
            &mut state,
            &mut output,
        )
        .unwrap();
        let previous_current = state.current;
        let previous_increment = state.increment;
        fill_callback_control(&[0.0, 1.0], 0.0, 96, 1.0, [], &mut state, &mut output).unwrap();
        let retargeted = previous_current + (1.0 - previous_current) / 96.0;
        assert_eq!(output[0], f64::from(retargeted));
        assert!(output[0] < f64::from(previous_current + previous_increment));
    }
}

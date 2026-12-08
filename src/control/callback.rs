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
    first + (last - first) * (position - left as f32)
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
    let transform = |raw| {
        let value = map_control(points, raw);
        if step > 0.0 {
            (value / step).trunc() * step
        } else {
            value
        }
    };
    let mut value = transform(initial);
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
            // The final accumulated value can differ from the event target.
            // Keep it through the callback so smoothing retargets on the next one.
            for frame in &mut output[cursor..offset] {
                *frame = f64::from(value);
                value += increment;
            }
            cursor = offset;
        } else if (next - value).abs() < step {
            output[cursor..offset].fill(f64::from(value));
            value = next;
            cursor = offset;
        } else {
            let levels = ((next - value).abs() / step) as usize;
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CallbackControlState, fill_callback_control};

    #[test]
    fn linear_ramp_retains_the_accumulated_callback_endpoint() {
        let mut state = CallbackControlState::new(1.0);
        let mut output = [0.0; 256];
        fill_callback_control(
            &[0.0, 1.0],
            0.0,
            0,
            1.0,
            [(182, 0.0)],
            &mut state,
            &mut output,
        )
        .unwrap();
        assert_eq!(output[0], 1.0);
        assert_eq!(output[182], f64::from(-0.0000026235357_f32));
        assert_eq!(output[255], output[182]);
    }
}

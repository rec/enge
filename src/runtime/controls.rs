//! Shared bounded control ramps, addressed contexts and voice bindings.
use crate::error::{NativeError, NativeResult};
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use ufor::modulation::math::{Mapping, add_partial};
use ufor::samples::controls::{FrameRamp, FrameSmoothing};

#[derive(Clone, PartialEq)]
pub(crate) struct ControlDefinition {
    pub(crate) default: f64,
    smoothing: FrameSmoothing,
    pub(crate) scope: usize,
    pub(crate) parameter: usize,
    pub(crate) operation: usize,
    pub(crate) minimum: f64,
    pub(crate) maximum: f64,
}

#[derive(Clone)]
pub(crate) struct ControlBank {
    pub(crate) control_definitions: Vec<ControlDefinition>,
    pub(crate) control_states: Vec<FrameRamp>,
    pub(crate) voice_values: Vec<f64>,
    pub(crate) context_kinds: Vec<usize>,
    pub(crate) context_states: Vec<FrameRamp>,
    pub(crate) voice_part_contexts: Vec<usize>,
    pub(crate) voice_trigger_contexts: Vec<usize>,
}

impl ControlBank {
    pub(crate) fn reset_voice(&mut self, voice: usize) {
        self.voice_part_contexts[voice] = usize::MAX;
        self.voice_trigger_contexts[voice] = usize::MAX;
        for (source, definition) in self.control_definitions.iter().enumerate() {
            self.voice_values[voice * self.control_definitions.len() + source] = definition.default;
        }
    }

    pub(crate) fn contributions(
        &self,
        voice: usize,
        parameter: usize,
        maps: &[Mapping],
        partials: &mut [f64],
        count: &mut usize,
    ) -> NativeResult<f64> {
        let mut product = 1.0;
        for (source, definition) in self.control_definitions.iter().enumerate() {
            if definition.parameter != parameter {
                continue;
            }
            let mapping = maps
                .get(source)
                .ok_or(NativeError::Message("Missing modulation mapping"))?;
            let amount = mapping.value(self.value(voice, source)?)?;
            if definition.operation == 0 {
                add_partial(partials, count, amount)?;
            } else {
                product *= amount;
            }
        }
        Ok(product)
    }

    pub(crate) fn new(
        control_definitions: Vec<ControlDefinition>,
        control_states: Vec<FrameRamp>,
        voices: usize,
        capacity: usize,
    ) -> Self {
        let context_states = (0..capacity).flat_map(|_| control_states.clone()).collect();
        let voice_values = (0..voices)
            .flat_map(|_| control_definitions.iter().map(|d| d.default))
            .collect();
        Self {
            control_definitions,
            control_states,
            voice_values,
            context_states,
            context_kinds: vec![0; capacity],
            voice_part_contexts: vec![usize::MAX; voices],
            voice_trigger_contexts: vec![usize::MAX; voices],
        }
    }

    pub(crate) fn value(&self, voice: usize, source: usize) -> NativeResult<f64> {
        let definition = &self.control_definitions[source];
        if definition.scope == 3 {
            return Ok(self.voice_values[voice * self.control_definitions.len() + source]);
        }
        let state = match definition.scope {
            0 => &self.control_states[source],
            1 => self.context_state(self.voice_part_contexts[voice], source, 1)?,
            _ => self.context_state(self.voice_trigger_contexts[voice], source, 2)?,
        };
        Ok(state.value(definition.smoothing))
    }

    pub(crate) fn advance(&mut self) {
        for (source, state) in self.control_states.iter_mut().enumerate() {
            if self.control_definitions[source].scope == 0 {
                state.advance();
            }
        }
        for context in 0..self.context_kinds.len() {
            let kind = self.context_kinds[context];
            if kind == 0 {
                continue;
            }
            for source in 0..self.control_definitions.len() {
                if self.control_definitions[source].scope == kind {
                    let state =
                        &mut self.context_states[context * self.control_definitions.len() + source];
                    state.advance();
                }
            }
        }
    }

    pub(crate) fn apply(&mut self, action: &[f64]) -> NativeResult<()> {
        let kind = action[1] as usize;
        let voice = action[2] as usize;
        if action.iter().any(|v| !v.is_finite())
            || action[1] != kind as f64
            || action[2] != voice as f64
            || ((kind == 5 || kind == 8) && voice >= self.voice_part_contexts.len())
        {
            return Err(NativeError::Message("Invalid native control action"));
        }
        match kind {
            8 => {
                let source = action[3] as usize;
                let Some(definition) = self.control_definitions.get(source) else {
                    return Err(NativeError::Message("Invalid voice event source"));
                };
                if action[3] != source as f64
                    || definition.scope != 3
                    || action[4] < definition.minimum
                    || action[4] > definition.maximum
                {
                    return Err(NativeError::Message("Invalid voice event value"));
                }
                self.voice_values[voice * self.control_definitions.len() + source] = action[4];
            }
            4 => {
                let Some(definition) = self.control_definitions.get(voice).cloned() else {
                    return Err(NativeError::Message("Invalid synth runtime control"));
                };
                if action[3] < definition.minimum || action[3] > definition.maximum {
                    return Err(NativeError::Message("Invalid synth control value"));
                }
                let context = decode_context(action[4], self.context_kinds.len())?;
                let state = self.control_state_mut(voice, context)?;
                state.retarget(action[3], definition.smoothing);
            }
            5 => {
                let part = decode_context(action[3], self.context_kinds.len())?;
                let trigger = decode_context(action[4], self.context_kinds.len())?;
                if part.is_some_and(|context| self.context_kinds[context] != 1)
                    || trigger.is_some_and(|context| self.context_kinds[context] != 2)
                {
                    return Err(NativeError::Message("Invalid voice control contexts"));
                }
                self.voice_part_contexts[voice] = part.unwrap_or(usize::MAX);
                self.voice_trigger_contexts[voice] = trigger.unwrap_or(usize::MAX);
            }
            6 => {
                if voice >= self.context_kinds.len() || self.context_kinds[voice] != 0 {
                    return Err(NativeError::Message("Invalid synth control context"));
                }
                let context_kind = action[3] as usize;
                if action[3] != context_kind as f64 || !(1..=2).contains(&context_kind) {
                    return Err(NativeError::Message("Invalid synth context kind"));
                }
                self.context_kinds[voice] = context_kind;
                let sources = self.control_definitions.len();
                for source in 0..sources {
                    let default = self.control_definitions[source].default;
                    self.context_states[voice * sources + source] = FrameRamp::new(default);
                }
            }
            7 => {
                let source = action[3] as usize;
                if voice >= self.context_kinds.len()
                    || action[3] != source as f64
                    || source >= self.control_definitions.len()
                    || action[4] < self.control_definitions[source].minimum
                    || action[4] > self.control_definitions[source].maximum
                    || self.context_kinds[voice] != self.control_definitions[source].scope
                {
                    return Err(NativeError::Message("Invalid synth context value"));
                }
                let index = voice * self.control_definitions.len() + source;
                self.context_states[index] = FrameRamp::new(action[4]);
            }

            _ => return Err(NativeError::Message("Unknown native control action")),
        }
        Ok(())
    }
    fn context_state(
        &self,
        context: usize,
        source: usize,
        kind: usize,
    ) -> NativeResult<&FrameRamp> {
        self.context_kind(context, kind)?;
        Ok(&self.context_states[context * self.control_definitions.len() + source])
    }

    pub(crate) fn context_kind(&self, context: usize, kind: usize) -> NativeResult<()> {
        if context >= self.context_kinds.len() || self.context_kinds[context] != kind {
            return Err(NativeError::Message("Voice is missing its control context"));
        }
        Ok(())
    }

    fn control_state_mut(
        &mut self,
        source: usize,
        context: Option<usize>,
    ) -> NativeResult<&mut FrameRamp> {
        let scope = self.control_definitions[source].scope;
        if scope == 0 && context.is_none() {
            return Ok(&mut self.control_states[source]);
        }
        let Some(context) = context else {
            return Err(NativeError::Message(
                "Control action is missing its context",
            ));
        };
        if self.context_kinds[context] != scope {
            return Err(NativeError::Message("Control action has the wrong context"));
        }
        Ok(&mut self.context_states[context * self.control_definitions.len() + source])
    }

    pub(crate) fn retire_trigger_contexts(&mut self, active: &[bool]) {
        for context in 0..self.context_kinds.len() {
            if self.context_kinds[context] == 2
                && !active
                    .iter()
                    .enumerate()
                    .any(|(voice, active)| *active && self.voice_trigger_contexts[voice] == context)
            {
                self.context_kinds[context] = 0;
            }
        }
    }
}
fn decode_context(value: f64, capacity: usize) -> NativeResult<Option<usize>> {
    if value == -1.0 {
        return Ok(None);
    }
    let context = value as usize;
    if value != context as f64 || context >= capacity {
        return Err(NativeError::Message("Invalid synth control context"));
    }
    Ok(Some(context))
}

pub(crate) fn control_definitions(
    values: PyReadonlyArray2<'_, f64>,
    smoothing: &[(u64, u64)],
) -> NativeResult<(Vec<ControlDefinition>, Vec<FrameRamp>)> {
    if values.shape()[1] != 6
        || values.shape()[0] != smoothing.len()
        || values.as_array().iter().any(|v| !v.is_finite())
    {
        return Err(NativeError::Message("Invalid synth runtime controls"));
    }
    let mut definitions = Vec::with_capacity(values.shape()[0]);
    let mut states = Vec::with_capacity(values.shape()[0]);
    for (row, &(numerator, denominator)) in values.as_array().rows().into_iter().zip(smoothing) {
        let smoothing = FrameSmoothing::new(numerator, denominator)
            .map_err(|_| NativeError::Message("Invalid synth runtime controls"))?;
        let scope = row[1] as usize;
        let parameter = row[2] as usize;
        let operation = row[3] as usize;
        if row[1] != scope as f64
            || scope > 3
            || row[2] != parameter as f64
            || row[3] != operation as f64
            || operation > 1
            || row[4] > row[5]
            || row[0] < row[4]
            || row[0] > row[5]
        {
            return Err(NativeError::Message("Invalid synth runtime control"));
        }
        definitions.push(ControlDefinition {
            default: row[0],
            smoothing,
            scope,
            parameter,
            operation,
            minimum: row[4],
            maximum: row[5],
        });
        states.push(FrameRamp::new(row[0]));
    }
    Ok((definitions, states))
}

//! Shared bounded control ramps, addressed contexts and voice bindings.
use crate::error::{NativeError, NativeResult};
use engelfo::stage_capture::callback::{ControlEvent, queued_control_value};
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use ufor::samples::controls::{FrameRamp, FrameSmoothing};

mod callback;
use callback::CallbackControls;
pub(crate) use callback::{CallbackControlInput, KEY_PRESSURE_ACTION};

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
    callback_initial: Vec<f32>,
    callback_depths: Option<CallbackControls>,
}

#[derive(Clone, Copy)]
pub(crate) struct CallbackFrame<'a> {
    pub(crate) offset: u32,
    pub(crate) actions: &'a [f64],
}

impl ControlBank {
    pub(crate) fn reset_voice(&mut self, voice: usize) {
        self.voice_part_contexts[voice] = usize::MAX;
        self.voice_trigger_contexts[voice] = usize::MAX;
        for (source, definition) in self.control_definitions.iter().enumerate() {
            self.voice_values[voice * self.control_definitions.len() + source] = definition.default;
        }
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
            callback_initial: Vec::new(),
            callback_depths: None,
        }
    }

    pub(crate) fn value(&self, voice: usize, source: usize) -> NativeResult<f64> {
        let definition = &self.control_definitions[source];
        if let Some(callback) = self
            .callback_depths
            .as_ref()
            .filter(|_| matches!(definition.scope, 1 | 2))
        {
            let context = if definition.scope == 1 {
                self.voice_part_contexts[voice]
            } else {
                self.voice_trigger_contexts[voice]
            };
            self.context_kind(context, definition.scope)?;
            if let Some(value) = callback.value(context, source) {
                return Ok(value);
            }
        }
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

    pub(crate) fn enable_envelope_callbacks(&mut self) {
        self.callback_initial.resize(self.context_states.len(), 0.0);
    }

    pub(crate) fn prepare_callback_depths(
        &mut self,
        inputs: Vec<CallbackControlInput>,
        frames: usize,
        rate: f32,
    ) -> NativeResult<()> {
        if !inputs.is_empty() {
            self.callback_depths = Some(CallbackControls::prepare(
                inputs,
                &self.control_definitions,
                self.context_kinds.len(),
                frames,
                rate,
            )?);
        }
        Ok(())
    }

    pub(crate) fn same_callback_depths(&self, other: &Self) -> bool {
        match (&self.callback_depths, &other.callback_depths) {
            (None, None) => true,
            (Some(a), Some(b)) => a.same_definition(b),
            _ => false,
        }
    }

    pub(crate) fn set_key_pressure_rate_offset(&mut self, offset: Option<usize>) {
        if let Some(callback) = &mut self.callback_depths {
            callback.set_key_pressure_rate_offset(offset);
        }
    }

    pub(crate) fn start_callback_depths(
        &mut self,
        frames: usize,
        actions: &[f64],
    ) -> NativeResult<()> {
        if let Some(callback) = &mut self.callback_depths {
            callback.start(
                frames,
                actions,
                &self.control_definitions,
                &self.context_kinds,
                &self.context_states,
            )?;
        }
        Ok(())
    }

    pub(crate) fn start_envelope_callback(&mut self) {
        let sources = self.control_definitions.len();
        for (index, initial) in self.callback_initial.iter_mut().enumerate() {
            let definition = &self.control_definitions[index % sources];
            *initial = if self.context_kinds[index / sources] == 1 {
                self.context_states[index].value(definition.smoothing) as f32
            } else {
                definition.default as f32
            };
        }
    }

    pub(crate) fn callback_value(
        &self,
        voice: usize,
        source: usize,
        offset: u32,
        actions: &[f64],
    ) -> Result<f32, engelfo::Error> {
        let context = self.voice_part_contexts[voice];
        if self.context_kinds.get(context) != Some(&1)
            || self
                .control_definitions
                .get(source)
                .is_none_or(|d| d.scope != 1)
        {
            return Err(engelfo::Error::InvalidSignal);
        }
        let initial = self
            .callback_initial
            .get(context * self.control_definitions.len() + source)
            .ok_or(engelfo::Error::InvalidSignal)?;
        let events = actions.chunks_exact(6).filter_map(|row| {
            (row[1] == 7.0 && row[2] == source as f64 && row[4] == context as f64).then(|| {
                ControlEvent {
                    offset: row[0] as u32,
                    value: row[3] as f32,
                }
            })
        });
        Ok(queued_control_value(*initial, offset, events))
    }

    pub(crate) fn advance(&mut self) {
        if let Some(callback) = &mut self.callback_depths {
            callback.advance();
        }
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

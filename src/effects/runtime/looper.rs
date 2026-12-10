//! Prepared storage for frame-timed loop recording and playback.

use crate::error::{NativeError, NativeResult};
use numpy::ndarray::Array2;
use std::collections::VecDeque;
use ufor::effects::actions::LooperCommand;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Idle,
    Recording,
    Playing,
}

#[derive(Clone, Copy)]
pub(super) struct ScheduledCommand {
    pub(super) frame: usize,
    pub(super) command: LooperCommand,
}

pub(super) struct Looper {
    pub(super) samples: Array2<f64>,
    pub(super) mode: Mode,
    pub(super) length: usize,
    pub(super) cursor: usize,
    pub(super) pending: VecDeque<ScheduledCommand>,
    pub(super) delay: usize,
    pub(super) capacity: usize,
}

impl Clone for Looper {
    fn clone(&self) -> Self {
        let mut pending = VecDeque::with_capacity(self.capacity);
        pending.extend(self.pending.iter().copied());
        Self {
            samples: self.samples.clone(),
            mode: self.mode,
            length: self.length,
            cursor: self.cursor,
            pending,
            delay: self.delay,
            capacity: self.capacity,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.samples.assign(&source.samples);
        self.mode = source.mode;
        self.length = source.length;
        self.cursor = source.cursor;
        self.pending.clear();
        self.pending.extend(source.pending.iter().copied());
    }
}

impl Looper {
    pub(super) fn new(frames: usize, channels: usize, delay: usize, capacity: usize) -> Self {
        Self {
            samples: Array2::zeros((frames, channels)),
            mode: Mode::Idle,
            length: 0,
            cursor: 0,
            pending: VecDeque::with_capacity(capacity),
            delay,
            capacity,
        }
    }

    pub(super) fn same_capacity(&self, other: &Self) -> bool {
        self.samples.raw_dim() == other.samples.raw_dim()
            && self.delay == other.delay
            && self.capacity == other.capacity
    }

    pub(super) fn enqueue(&mut self, frame: usize, command: LooperCommand) -> NativeResult<()> {
        if self.pending.len() == self.capacity {
            return Err(NativeError::Message("Looper command capacity exhausted"));
        }
        let frame = frame
            .checked_add(self.delay)
            .ok_or(NativeError::Message("Looper command frame overflow"))?;
        self.pending.push_back(ScheduledCommand { frame, command });
        Ok(())
    }

    fn record(&mut self, input_ended: bool) -> NativeResult<()> {
        if input_ended {
            return Err(NativeError::Message("Looper recording requires live input"));
        }
        self.mode = Mode::Recording;
        self.length = 0;
        self.cursor = 0;
        Ok(())
    }

    fn play(&mut self) -> NativeResult<()> {
        if self.length == 0 {
            return Err(NativeError::Message("Looper playback requires a recording"));
        }
        self.mode = Mode::Playing;
        self.cursor = 0;
        Ok(())
    }

    fn stop(&mut self) {
        self.mode = Mode::Idle;
        self.cursor = 0;
    }

    pub(super) fn process(
        &mut self,
        wet: &mut [f64],
        frame: usize,
        input_ended: bool,
    ) -> NativeResult<bool> {
        while let Some(action) = self.pending.front().filter(|action| action.frame <= frame) {
            let command = action.command;
            self.pending.pop_front();
            match command {
                LooperCommand::Record => self.record(input_ended)?,
                LooperCommand::Play => self.play()?,
                LooperCommand::Stop => self.stop(),
            }
        }
        if self.mode == Mode::Playing {
            for (output, sample) in wet.iter_mut().zip(self.samples.row(self.cursor)) {
                *output = *sample;
            }
            self.cursor = (self.cursor + 1) % self.length;
            return Ok(false);
        }
        if input_ended {
            self.stop();
            return Ok(self.pending.is_empty());
        }
        if self.mode == Mode::Recording && self.length < self.samples.nrows() {
            for (stored, sample) in self.samples.row_mut(self.length).iter_mut().zip(wet) {
                *stored = *sample;
            }
            self.length += 1;
        }
        Ok(false)
    }
}

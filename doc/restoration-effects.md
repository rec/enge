# Conservative audio restoration

## Noise gate, hum and DC

Use the [linked peak gate](dynamics-effects.md) for quiet passages. For
continuous mains hum, a narrow notch at the measured 50 or 60 Hz
fundamental preserves the nearby passband. Add further notches only for
audible harmonics. A 20 Hz one-pole highpass removes DC and low-frequency
drift. Both filters keep their states warm through bypass and retire after
the residual tail. The regression measures DC and 60 Hz suppression
alongside the amplitude of a 990 Hz passband tone.

## Click reduction

The click reducer uses one frame of lookahead and keeps the channel layout.
It tests each channel independently. Let the previous, center, and next
samples be (l), (c), and (r), and let (T) be the positive amplitude
threshold. It replaces the center with the average of its neighbours when
both differences (c-l) and (c-r) exceed (T) in the same direction and
the neighbours differ by at most (T/4). It keeps the original samples in
its input history, including samples it repairs at the output.

The first and last samples have only one neighbour and pass through
unaltered. An isolated spike can be removed while steps, consecutive spikes,
and disagreements between neighbours pass through. The input ends on its
declared frame. The processor emits its final delayed real sample and
retires on the following frame.

Dry and wet paths both have one frame of latency. Mix and bypass changes
follow that delay, and bypass keeps the detector history warm. A checkpoint
retains the preceding two frames and their validity so the next block can
make the same decision at a block boundary.

## Spectral denoising

The denoiser subtracts an authored noise magnitude from each analysis bin
while preserving the bin's phase. The noise magnitude is in sample units,
with the FFT magnitude divided by the sum of the analysis window. A per-bin
gain floor preserves an authored fraction of the original magnitude, including
below the subtraction threshold. The host can choose the threshold from a
quiet section of the recording. The processor keeps that setting fixed
throughout a render.

The denoiser uses the 1,024-frame sine window and 256-frame hop shared by
the other spectral effects. It adds 1,024 frames of latency to dry and wet
audio and gives each channel independent analysis and synthesis. It clears
input history with zeros after input end, emits the pending overlap, and
then retires. A checkpoint keeps the input history, pending overlap, and
end timing.

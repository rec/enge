# Sidechain pump

In the audio-keyed profile, a linked peak Follower reads a named detector
stream. Use a short attack and an authored release to set the gain shape.
Map follower level 0 to 0 dB and level 1 to −18 dB on a Gain processor on
the program path. The Gain responds on the same frame. The detector
contributes a control signal and can end while the program keeps playing.

For an event-keyed pump, submit two Gain parameter actions at the trigger
frame. Give the first action an immediate dip and give the second a higher
ordinal and an authored duration to recover to unity. For example, −18 dB
followed by a 7,200-frame linear dB ramp to 0 dB gives a 150 ms release at
48 kHz. A new ordered pair can retrigger the dip during recovery.

Both graphs have zero intrinsic latency. The Follower state and any
running recovery ramp live in the ordinary effect checkpoint.

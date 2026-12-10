# Frame-timed looper

`Looper` records one input into a prepared finite buffer and plays the clip at
its recorded period. It preserves channel order and adds zero graph latency.
Set `maximum_recording_seconds` to reserve storage. The duration rounds to
frames with ties to even and must contain at least one frame. Once the buffer is
full, recording keeps its first frames and subsequent input passes through.

Use `LooperAction` with `command` set to `record`, `play` or `stop`.

- Record clears the old clip and includes the action frame in the new recording.
- Play starts reading the first recorded frame at the action frame. It excludes
  that frame from the recording. The end wraps directly to the beginning, so
  a nonmatching seam can click.
- Stop returns to dry at the action frame. It retains the clip for another play.

Actions execute on the processor's aligned input timeline in frame and ordinal
order. The prepared `maximum_pending_actions` queue defaults to 64 and
rejects overflow. Play requires a nonempty clip. Record requires a live input.
When the input ends, an active loop keeps playing until a looper or graph stop.
An ended input cannot supply further recording frames.

Mix and bypass use the common graph controls. Playback position continues
when mixed out or bypassed. Snapshot state includes the recorded samples,
recorded length, current mode, playback position and pending actions.
The host schedules commands and owns file operations.

The timing harness exercises the recorded buffer at its configured capacity.
For example, after building the ordinary wheel, run:

```sh
uv run --no-sync python scripts/benchmark_live.py --capture looper --capture-window-seconds '2 s' --seconds '8 s' --voices 16 --effect-actions 64 --block-frames 64
```

## Verification

The full allocation-audited run passed 3,904 tests with 29 skips. The two
looper regressions also passed on the newer main base, covering aligned
actions, warm bypass, exact period, recording capacity, portable checkpoint
exchange and native live replay.

The ordinary build was measured sequentially at the two-second capacity with
16 voices and 64 effect actions per callback. Times are microseconds.

| Frames | Median | p99 | Maximum | First | Budget | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 356.8 | 463.5 | 3660.3 | 686.9 | 1333.3 | 6/6000 |
| 256 | 839.4 | 1074.8 | 12180.7 | 1083.2 | 5333.3 | 4/1500 |
| 1024 | 2796.9 | 2945.7 | 2982.2 | 3031.5 | 21333.3 | 0/375 |

These are finite CPU timing observations on the development machine.

## Additional work beyond the prompt

None.

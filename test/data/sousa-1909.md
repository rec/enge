# Blind surface noise trial

The six-second excerpt comes from Sousa's Band, *Stars and Stripes
Forever*, recorded for Edison Records in November 1909. The source is a
[public-domain transfer on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Sousa%27s_band.stars_stripes_forever.EDIS-SRP-0194-20.ogg)
from the US National Park Service. The Ogg copy has already been trimmed
and compressed. Keep that in mind when judging high-frequency detail.

To reproduce the fixture from the downloaded original, use FFmpeg from
the repository root with a new output path.

```sh
ffmpeg -i target/sousa-1909.ogg -t 6 -ar 48000 -c:a pcm_s16le -n test/data/sousa-1909.wav
```

The Ogg SHA-256 is `c7f8efe0f59318c2ae725080d45cffb71fe73b90818f02bdff4c7f6bd6d8a364`.

Run the trial from an installed checkout.

```sh
uv run --no-sync pytest -s -n 0 -m release_qualification test/test_audition.py
```

Give the listener only the printed directory's `listening` subdirectory.
Keep playback volume fixed. Ask which cue matches X, then which version
preserves the brass attacks, percussion and quiet detail best. Record the
answers before opening `answer.json`. A single trial can reveal a problem
but cannot establish statistical significance.

The initial listening trial was inconclusive. No A/B choice was scored.
The measured reduction in lead-in noise does not establish whether the
repair preserved quiet musical detail.

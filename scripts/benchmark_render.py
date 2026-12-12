"""Measure offline rendering after plan preparation, including temporary audio."""

import tracemalloc
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np
from ufor.events import Release, Trigger
from ufor.samples.instrument import SampleInstrumentScore
from ufor.time import TickRange

from enge import render, sample_instrument
from enge.presets import Patch


def main() -> None:
    rate = 48000
    frames = 10 * rate
    score, _ = Patch(engine="synth").prepare_score(rate)
    parts = {
        f"part-{i}": render._ArrangementPart(
            origin="music:/synth.toml",
            score=score.model_dump_json(),
            window=TickRange(start=0, end=frames),
            events=[
                Trigger(
                    tick=0, ordinal=0, part="main", trigger_id="a", key=69, pitch_hz=440
                ),
                Release(tick=frames - rate, ordinal=1, part="main", trigger_id="a"),
            ],
        )
        for i in range(8)
    }
    plan = render._ArrangementRender(
        sample_rate=rate,
        channels=["left", "right"],
        start=0,
        end=frames,
        output="main",
        gain=1,
        instances=parts,
        buses=[],
        clips=[
            render._ArrangementClip(
                part=n,
                track="main",
                source_start=0,
                start=0,
                end=frames,
                gain=1 / len(parts),
            )
            for n in parts
        ],
    )
    with TemporaryDirectory() as directory:
        root = Path(directory)
        started = process_time()
        files = render._render_arrangement_parts(plan, root, 4096, "native", None)
        size = sum(p.stat().st_size for p in set(files.values()))
        with closing(render._arrangement_blocks(plan, files, 4096)) as blocks:
            render.write_flac(blocks, root / "mix.flac", rate)
        print(
            f"Eight layers used {process_time() - started:.3f} CPU s, "
            f"{size} temporary bytes"
        )
        print("Mix SHA256", sha256((root / "mix.flac").read_bytes()).hexdigest())

        audio = np.linspace(-1, 1, 60 * rate * 2).reshape(-1, 2)
        tracemalloc.start()
        started = process_time()
        render.write_flac([audio], root / "minute.flac", rate)
        elapsed = process_time() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(
            f"One minute used {elapsed:.3f} CPU s, {peak} peak traced bytes above input"
        )
        print("Block SHA256", sha256((root / "minute.flac").read_bytes()).hexdigest())

    sample, assets = Patch(engine="sample").prepare_score(rate)
    if not isinstance(sample, SampleInstrumentScore):
        raise TypeError("Expected a sampler preset")
    sampler = sample_instrument.OfflineSampler(
        sample_instrument.prepare(sample, assets), "native"
    )
    # A resting track still advances on every block of a multi-part session.
    block = 4096
    started = process_time()
    for i in range(10000):
        sampler.advance([], i * block, (i + 1) * block)
    elapsed = process_time() - started
    tracemalloc.start()
    sampler.advance([], 10000 * block, 10001 * block)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Resting sampler used {elapsed:.3f} CPU s, {peak} peak bytes per block")


if __name__ == "__main__":
    main()

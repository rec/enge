# Export a restoration

Give each 48 kHz derivative a new directory. Record measurements from
the original separately from edits made to the copy. Use zero-based
original channels and frame ranges with an exclusive stop.

```python
from pathlib import Path
import numpy as np
from enge.processing_record import Edit, Observation, export_restoration
from enge.restoration import Span, repair_pops

original = np.zeros((48000, 1))
original[12000] = 0.6
span = Span(channel=0, start=12000, stop=12001)
fixed, review = repair_pops(original, [span])
peak = Observation(span=span, measurement="peak", value=0.6, unit="amplitude")
edits = [] if review else [Edit(operation="repair_pops", spans=[span],
                                reconstructed=True)]
record = export_restoration(
    Path("take-01"), original, fixed, channels=["mono"],
    edits=edits, observations=[peak], review=review,
)
```

List edits in application order. Include the settings, seeds and noise
selections you used. Mark reconstructed audio as estimated. Name any
alternate transfer in the edit and supply its `Recording.measure(...)`
entry in `references`. Include calibration details for physical measurements.

- `derivative.wav` contains PCM32 audio. Lower `export_gain` if peaks exceed 1.
- `measurements.csv` lists the original observations.
- `record.json` includes the edit history, unresolved selections, software
  versions and SHA-256 hashes. Sample hashes cover decoded arrays before
  export gain. The WAV hash covers the delivered file.

Keep the original files and any supplied references. The record describes
the operations you report. It cannot infer unreported changes.

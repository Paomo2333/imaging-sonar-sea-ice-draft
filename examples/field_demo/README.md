# Selected field sonar pings for the workflow demo

This example contains 30 approximately evenly selected field sonar pings.
The source is the first imaging sonar segment recorded on 20 August 2025.
The zero-based source ping indices range from 2500 through 4010 inclusive,
with adjacent selected pings 50 or 55 source indices apart. These pings are
not a continuous sequence of every acquired ping.

## Files

- `sonar_field_30_pings.nc`: selected unmodified sonar echo values and
  per-ping acquisition and geometry metadata. `source_ping_index` preserves
  the zero-based ping index in the original NetCDF file.
- `motion_at_selected_pings.csv`: time, AUV depth, filtered roll and filtered
  pitch, linearly interpolated to each selected sonar ping timestamp. No
  navigation positions or full motion record are included.
- `ping_index.csv`: mapping between the zero-based index within this subset,
  the original zero-based ping index, the sonar ping number, and Unix timestamp.
- `legacy_nc1_parameters.json`: the historical NC1 selected gray-suppression
  and binary segmentation parameters, plus the selected roll sign.
- `sonar_workflow_30pings.gif`: a six-panel workflow visualization of these
  pings, rendered with the selected parameters and no manual masks. The 4 fps
  playback is for presentation, not real-time sampling.

The demo NetCDF has 30 ping entries indexed 0–29. These are **not** the
original ping indices: use `source_ping_index` or `ping_index.csv` to trace
the selected pings back to their original indices.

## Example run

After installing the repository dependencies, run from the repository root:

```bash
python run_pipeline.py \
  --nc-file examples/field_demo/sonar_field_30_pings.nc \
  --motion-file examples/field_demo/motion_at_selected_pings.csv \
  --algorithm-config examples/field_demo/legacy_nc1_parameters.json \
  --output-root outputs/field_demo \
  --start-ping 0 --end-ping 2 --ping-step 1 \
  --grid-range-mode fixed --grid-range-max 15 --binary-tuning-workers 1
```

This command demonstrates the first three pings. To run all selected pings,
change `--end-ping 2` to `--end-ping 29`. The sampling step is 1 because the
file itself is already subsampled. On Windows, if the NetCDF library cannot
open a path containing non-ASCII characters, copy the demo files to a short
ASCII-only path and use those paths in the command.

The included inputs are a small field-data example, not the complete survey or
a full reproduction package. The example fixes the historical selected gray
and binary parameters and runs without manual masks. Five of the selected
pings had manual noise-removal edits in the historical processing; those edits
are not included, so their outputs can differ. Other settings use the
public implementation's defaults; exact equivalence to the historical processing
must be checked separately. The remaining
observations may be made available by the corresponding author upon reasonable
request and subject to permission.

In a 30-ping smoke run with this historical-parameter configuration and no
manual masks, the current public implementation completed all pings and flagged
29 low-confidence candidates. Binary summary metrics also differ from historical
outputs on pings without manual edits, so this is an executable demonstration
of the released code, not an exact reproduction of the historical results.


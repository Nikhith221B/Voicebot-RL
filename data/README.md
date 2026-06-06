# Data

## `raw/`

Contains the call transcripts (~1,500 `.txt` files). The training CLI reads
this directory by default (`--data data/raw`).

## Outputs

Pipeline outputs (parsed calls, transitions, policies, reports) are written to
`runs/<run_name>/` via `--out`, not under `data/`.

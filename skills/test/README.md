# Helical VLM Vetter Test

This folder contains a focused test runner that combines:

- Skill: `skills/helicalpile.md`
- PDF: `docs/Helical Piles/26-01-080 Helical Pile Review.pdf`
- VLM extraction + structured vetter response

## Run

From repo root:

`python skills/test/run_helical_vlm_vetter.py`

Optional:

- `--max-pages 3` to run on first 3 pages only
- `--vlm-model gpt-4.1-mini`
- `--reasoning-model gpt-4.1-mini`

## Outputs

- `skills/test/vlm_evidence.json` (reduced page-level VLM evidence)
- `skills/test/vetter_response.json` (final structured vetter response)
- `skills/test/.cache/` (per-page VLM cache)

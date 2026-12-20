# Checkpoint Audit Pack v0.2.2 (China Model Wire)

Records of public Hugging Face pages, file listings, config and index metadata, commit diffs and official docs for
three open-weight releases, with scripts that check the pack against itself and, if you run them, against the live repository.

Scope: Qwen4-35B-A3B (revision c93e56b), DeepSeek-V4.1-Flash-1214 (revision 1589eba), GLM-5.3-Flash (revision 46a050b).
Hand-checked by the editor on Dec 16, 2026; DeepSeek header decomposition added Dec 19, 2026 (E-029, corrections C-009).

## What this is not
Not a download or reproduction of any model run. No local inference was performed. Not a ranking. Not deployment advice.
No license has been chosen for this pack; do not assume one.

## Start here
1. `sha256sum -c SHA256SUMS` (macOS: `shasum -a 256 -c SHA256SUMS`)
2. `python3 scripts/validate.py`
3. `python3 tests/run_all.py` (rewrites TEST-REPORT.md; run step 1 first)
4. Follow REPRODUCE.md to recompute the Qwen index observations from the live repository.
5. `python3 scripts/reproduce.py --deepseek-live` recomputes the DeepSeek parameter decomposition from the 48 live shard headers (Range requests; headers only, no tensor data).

Python 3.8+ and the standard library are all that is needed.

## Layout
| Path | Contents |
|---|---|
| data/ | CSV and JSON records: evidence ledger, registry, shard diff, tensor mapping, watch baseline, claims map, expected values |
| drafts/ | The sample issue and the Reddit post exactly as drafted, checked against the ledger by claims_map.csv |
| scripts/ | preflight.py, reproduce.py, validate.py, build_visuals.py, check_visuals.py |
| tests/ | Fixtures builder, preflight assertion tests, and run_all.py (positive and negative tests) |
| visuals/ | Two text-only SVG graphics, mobile first |
| corrections.md | Corrections ledger |
| WATCH-RULES.md | Proposed rules for keeping the baseline current |
| ARTIFACT-MANIFEST.md | What each file is and how it is checked |

## Evidence levels
- L1 Documented: model cards, official docs.
- L2 Artifact-checked: Hugging Face metadata, file listings, config and index files, commit diffs.
- L3 Externally tested and L4 Independently reproduced: none in this pack. validate.py rejects them.

## Conventions
- Unknown means not found or not checked. n/a means not applicable.
- url_status human-checked means the editor opened the link; editor-provided means the editor supplied it; file within repo means a file inside a repo already listed.
- Parameter count is not disk size. Repo size is not VRAM.
- DeepSeek: the official launch post describes a 552B MoE; the Hugging Face repo lists 763B in safetensors. No official explanation was found in the sources checked, but the shard headers decompose the total (E-029): core 551,566,180,464 (the 552B) + engram 196,928,504,320 + MTP 14,225,362,530 + vision 485,268,480 = 763,205,315,794, plus 23,563,015,184 F8_E8M0 scale elements counted separately. The n-gram/MTP split in this pack is Qwen's, not DeepSeek's (C-009).
- A figure that was corrected is removed everywhere; corrections.md records that it was wrong without repeating it. validate.py fails if the figure reappears.
- Banned strings and unfinished-marker words are defined in scripts/validate.py.

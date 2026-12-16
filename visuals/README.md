# Visuals

Two text-only SVG graphics, built by `python3 scripts/build_visuals.py visuals`.

| File | Shows | Evidence |
|---|---|---|
| visual1_four_numbers.svg | 35B / 3B active, 57B in safetensors, 114 GB repo, VRAM unknown | E-001 to E-005 |
| visual2_where_pieces_sit.svg | 33 shard cells; n-gram embedding in files 1 to 11; MTP tensors and main-model tensors in files 31 to 33 | E-009, tensor_mapping.csv |

Embed: `![Four numbers, one checkpoint](visuals/visual1_four_numbers.svg)`

## Mobile check
`python3 scripts/check_visuals.py` checks, without rendering: well-formed XML; 390 px wide viewBox; body text at least 13 px
(grid numbers at least 11 px); estimated text right edge inside 366 px; every text colour at least 4.5:1 against every
background colour in the file; title and description present. These are estimates from character counts. To check by eye,
open each SVG in a phone browser at 100 % zoom and confirm that no line is cut off at the right edge.

Visual 2 colours files 1 to 11 for the n-gram embedding. Other tensors may also sit in those files; the pack did not map them.

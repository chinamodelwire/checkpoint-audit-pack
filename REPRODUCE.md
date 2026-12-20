# Independent reproduction guide

For a reader who has only this zip and a terminal. Nothing here asks you to trust the author's results.
Part 1 checks the pack's own logic offline. Part 2 recomputes the Qwen index observations from the live file and the DeepSeek parameter decomposition from live shard headers.
Part 3 is a click-by-click list for everything a script cannot read. Part 5 says what none of this proves.

## 0. What you need
- Python 3.8 or newer: `python3 --version`. Standard library only; no installs.
- Internet access to huggingface.co, api-docs.deepseek.com and docs.z.ai for Parts 2 and 3.
- Disk: under 1 MB for the pack. Part 2 downloads one small JSON file plus, for DeepSeek, 48 shard headers (about 12 MB total via Range requests). Step 2.6 is optional and needs about 114 GB.

## 1. Check the pack offline (about a minute)
1. `unzip checkpoint-audit-pack-v0.2.2.zip && cd checkpoint-audit-pack-v0.2.2`
2. `sha256sum -c SHA256SUMS` (macOS: `shasum -a 256 -c SHA256SUMS`). Every line must end in OK. Do this before step 4, because step 4 rewrites TEST-REPORT.md.
3. `python3 scripts/validate.py`. Expect `VALIDATION OK`.
4. `python3 tests/run_all.py`. Expect a line of the form `N of N checks behaved as expected`. Rows marked NEGATIVE are cases that must fail; they pass only when they fail in the stated way.
5. `python3 scripts/preflight.py --model deepseek --path api`. Expect a short KNOWN / CHECK / UNKNOWN printout and no verdict.

## 2. Recompute the Qwen index observations from the live repository
2.1 Open https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main. The pack was checked at revision c93e56b (a README-only commit dated Dec 8, 2026). If the top commit is different, the repository has changed since; write down what you see. Different numbers then are a finding, not a failure of the script.

2.2 Get the index file.
- Manual route: on that file page open `model.safetensors.index.json`, download it, and save it in the pack folder as `qwen_index.json`.
- Command route: `curl -L -o qwen_index.json https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b/model.safetensors.index.json`. Verified Dec 19, 2026: the short commit hash is accepted and reproduce.py passes all 9 checks on the downloaded index.

2.3 Sanity-check the file: `python3 -c "import json; d=json.load(open('qwen_index.json')); print(d['metadata'], len(d['weight_map']))"`. The pack records total_size 113646523896. The number of keys was not recorded, so there is nothing to compare it with.

2.4 Run: `python3 scripts/reproduce.py --index qwen_index.json`

2.5 Read the result.
- `RESULT: all 9 checks passed`: the live index matches the hand-verified numbers under the rules printed at the top of the output.
- `FAIL` lines: compare expected and observed. There are two possible causes. (a) The repository changed; see 2.1. (b) The key names differ from the default rules, which matched the live index at c93e56b on Dec 17 and Dec 19, 2026. To test (b), look in the index for one MTP key, one n-gram key, and the lm_head key, write a file `rules.json` such as `{"mtp_regex": "^mtp\\.", "ngram_regex": "ngram_embedding"}`, and rerun with `--rules-json rules.json`. The `matched_keys` block in the output shows which keys each rule caught.
- Exit code 2: the file is missing or is not valid JSON.

2.7 DeepSeek decomposition from live headers: `python3 scripts/reproduce.py --deepseek-live` (revision 1589eba by default; `--revision` to change). It fetches the index, then each of the 48 shard headers with HTTP Range requests, and checks core / engram / MTP / vision / total parameters and the F8_E8M0 scale count against data/expected_deepseek.json (E-029). Expect `RESULT: all 8 checks passed`. Counting rules are printed with every run: I8 expert tensors count x2 (fp4 packed), scales are not parameters. Run Dec 19, 2026: all 8 passed, header bytes 510,286,023,000 equal to the index total_size.

2.6 Optional and heavy: recompute total_size from shard headers. Download all 33 shard files (114 GB per the file page) into a folder named `shards` and run `python3 scripts/reproduce.py --index qwen_index.json --shards-dir shards`. The index's total_size is declared metadata; it cannot be recomputed from the index alone. This path was tested only on tiny synthetic files.

## 3. Hand-check what scripts cannot read
Open each link and compare with the "You should see" column. Values are as recorded on Dec 16, 2026, except E-029 (Dec 19, 2026).

| Evidence | Open | You should see |
|---|---|---|
| E-007 | https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d | Commit e45bb95, "Update MTP weights 1207", Dec 7 12:22 GMT. Four files changed: README.md and model-00031, model-00032, model-00033 of 00033. The editor recorded shard sizes of 3,990,681,344, 3,983,571,640 and 1,775,812,056 bytes before and after. Index and config are not in the diff. Where the page shows sizes was not recorded. |
| E-008 | https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main | Revision c93e56b, a README-only commit dated Dec 8, is the revision the pack was checked at |
| E-004, E-005 | https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main | 33 safetensors shards, 114 GB in total; index file model.safetensors.index.json |
| E-002, E-006, E-012, E-013 | https://huggingface.co/Qwen/Qwen4-35B-A3B | Card text: 20B-parameter n-gram embedding, 2B MTP module, Dec 7 update with main weights unchanged, tokenizer needs trust_remote_code=True, compatibility list Transformers / vLLM / SGLang / TokenSpeed |
| E-010, E-011 | config.json in the Qwen file page | 256 experts, 8 per token, 40 layers, vocab 248320, max_position 1048576, heads 8, ngram_size 3, ngram_vocab_base 10000000, mtp_num_hidden_layers 1, transformers_version 5.26.0.dev0 |
| E-014 | https://api-docs.deepseek.com/news/news260910/ | V4.1-Flash described as a 552B MoE, 8B input-side active, 16B output-side active |
| E-015 | https://api-docs.deepseek.com/news/news261214/ and https://api-docs.deepseek.com/quick_start/pricing/ | The API is served by DeepSeek-V4.1-Flash-1214 |
| E-016, E-017, E-028 | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 and its /tree/main | 763B parameters in safetensors; 510 GB in 48 shards; revision 1589eba dated Dec 14 |
| E-019 | config.json in the DeepSeek file page | fp8 quantization; expert dtype fp4; 384 experts, 6 per token; engram_num_embeddings about 384M x 2; engram_head_dim 256 |
| E-018, E-029 | The three DeepSeek pages above plus the Hugging Face repo; then `python3 scripts/reproduce.py --deepseek-live` | No official note relating 552B to 763B was found; the headers decompose 763,205,315,794 into core 551,566,180,464 + engram 196,928,504,320 + MTP 14,225,362,530 + vision 485,268,480, with 23,563,015,184 scale elements separate. If you find an official note, record it in corrections.md. |
| E-020, E-021, E-022, E-025 | https://huggingface.co/zai-org/GLM-5.3-Flash and its /tree/main | 320B total, 18B active, 321B in safetensors; 328 GB in 62 shards; config Glm5Next, hidden size 4096, fp8 label, MIT label; revision 46a050b dated Oct 15 |
| E-023 | https://docs.z.ai/guides/llm/glm-5.4 | GLM-5.4 called the latest flagship; Loop Transformer; 1M context |
| E-024 | https://huggingface.co/models?search=zai-org%2FGLM-5.4 | 0 results (one search, one day) |
| E-026, E-027 | The DeepSeek and GLM file pages | A LICENSE file is present. The pack did not read it and does not summarize its terms. |

## 4. Reporting a difference
Add a row to corrections.md with the next C-number, the date, the revision you saw, what differed, and the URL.
Update the affected evidence row. Then run `python3 scripts/validate.py`; it must still say `VALIDATION OK`.

## 5. What this does not prove
- It does not show how any runtime loads these checkpoints, or how much memory they need.
- It does not read tensor contents or explain what the shards 31 to 33 changes contain.
- It explains the arithmetic relation between DeepSeek's 552B and 763B figures from headers (E-029); it does not show how any runtime treats the engram, MTP or vision parts, and no official DeepSeek explanation was found.
- Labels for license, modality and context for DeepSeek and GLM came from an earlier brief and were not re-checked.
- The expected values are the editor's hand-verified readings. reproduce.py compares against them; it does not make them true.

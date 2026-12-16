# Corrections ledger (China Model Wire)

Policy: errors are corrected in the affected issue and logged here with date, what was
wrong, and what replaced it. "Published externally" is filled in by the editor.

| ID | Date found | What was wrong | Fix | Published externally |
|---|---|---|---|---|
| C-001 | 2026-12-16 | A draft gave DeepSeek-V4.1-Flash a total/active parameter figure attributed to the official API docs. Hand check of the official sources found no such figure. | Figure deleted everywhere. Replaced by the Sep 10 launch post figures (552B MoE; 8B input-side / 16B output-side active) with scope stated; the relation to the 763B safetensors count in the -1214 repo is unexplained in the official sources checked and is marked unverified. | Unknown |
| C-002 | 2026-12-16 | Draft said to "plan storage around 57B". A safetensors parameter count is not a storage size. | Removed. Parameter count, repo size and VRAM are now kept separate. | Unknown |
| C-003 | 2026-12-16 | Draft called GLM-5.3-Flash "mid-size" (320B total). | Removed. | Unknown |
| C-004 | 2026-12-16 | Draft implied GLM-5.4 weights do not exist. | Replaced by a scoped statement: a Hugging Face search for zai-org/GLM-5.4 returned no results on Dec 16. | Unknown |
| C-005 | 2026-12-16 | GLM-5.3-Flash update date cited as Oct 12. Hand check shows revision 46a050b dated Oct 15. | Oct 12 removed. The date is cited only together with revision 46a050b. | Unknown |
| C-006 | 2026-12-16 | Draft listed llama.cpp as compatible with Qwen4-35B-A3B. The card lists Transformers, vLLM, SGLang and TokenSpeed. | Removed; only the card's list is cited, as the vendor's claim. | Unknown |
| C-007 | 2026-12-16 | Draft used "latest" for open-weight releases without evidence. | Removed. | Unknown |
| C-008 | 2026-12-17 | scripts/reproduce.py embed regex also matched ple_embedding, so a live-index run scored 8/9. | Fixed the embed regex in v0.2.1; now 9/9, with lm_head and embed_tokens both in shard 32. SHA256SUMS pending update. | Dev.to comment reply, 2026-12-17 |

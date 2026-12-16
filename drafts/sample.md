**CHINA MODEL WIRE / SHIP OR SKIP: where should you spend your next hour of evaluation?**
*Dec 16 document & metadata review: Hugging Face pages, file listings, config and index files, official docs. No local inference tests.*

# The Model Name Is Not the Checkpoint

## The finding

Qwen4-35B-A3B has 35B total and 3B active parameters in its main model. Its Hugging Face repo lists 57B parameters in safetensors, and the card describes a 20B-parameter n-gram embedding and a 2B MTP module. Repository size is not VRAM.

| Model | Published architecture (source scope) | HF safetensors | Repo size |
|---|---|---|---|
| Qwen4-35B-A3B | 35B / 3B active | 57B | 114 GB, 33 shards |
| DeepSeek-V4.1-Flash-1214 | 552B MoE; 8B input / 16B output active (Sep 10 launch) | 763B | 510 GB, 48 shards |
| GLM-5.3-Flash | 320B / 18B active | 321B | 328 GB, 62 shards |

*Qwen, GLM: model cards. DeepSeek: Sep 10 launch post. How the September architecture figures relate to the -1214 checkpoint's safetensors parameter count is unverified.*

## The decisions (evaluation verdicts, not deployment advice)

**Qwen4-35B-A3B: TEST IF** you can find out how your runtime treats the n-gram embedding and MTP module. The index puts all 31 mtp.* tensors in shards 31–33, which also hold main-model tensors, so skipping those files skips more than MTP. Qwen says the Dec 7 update left main weights unchanged; the commit diff shows only those shards and the README changed, shard sizes identical. The tokenizer needs `trust_remote_code=True`: review, pin, isolate.

**DeepSeek-V4.1-Flash-1214: TEST IF** you can check the repo's file manifest and config against your runtime and hardware. Its config lists fp8 quantization and fp4 expert dtype; we draw no conclusion. If that's out of reach, the API is a separate path: official docs say it's served by -1214, but that isn't a local run.

**GLM-5.3-Flash: TEST IF** 5.3, not 5.4, is the generation you're evaluating. Z.ai's docs call GLM-5.4 the latest flagship; a Hugging Face search for zai-org/GLM-5.4 returned no results on Dec 16. Its config reads Glm5Next, hidden size 4096.

## What we haven't verified

Effective context. Qwen's components on real hardware. Whether GLM-5.4 weights exist elsewhere.

**Our next step, separate from these verdicts:** checkpoint inspection first; no full local inference this round.

---

**Research assets: Checkpoint Audit Pack v0.2.** Model registry, Qwen shard diff, tensor mapping, evidence ledger, corrections log: our hand-read records of public Hugging Face pages, file listings, config and index metadata, and official docs. Not a download or a reproduction of any model run. Reply to this issue to request the CSVs.

**Evidence status:** Checked Dec 16, 2026. Revisions: Qwen c93e56b (a Dec 8 README-only commit; the Dec 7 update is e45bb95), DeepSeek 1589eba, GLM 46a050b. Index and config observations are hand-read; the pack's scripts have been tested on synthetic fixtures and not yet run on the live index. We draw no conclusion about tensor contents. Compatibility claims, where cited, are the vendor's.

**Sources:**
Qwen: [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [file page](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main) · [Dec 7 commit e45bb95](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)
DeepSeek: [Sep 10 launch post](https://api-docs.deepseek.com/news/news260910/) · [-1214 release page](https://api-docs.deepseek.com/news/news261214/) · [pricing page](https://api-docs.deepseek.com/quick_start/pricing/) · [DeepSeek-V4.1-Flash-1214 on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [file page](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main)
GLM: [GLM-5.3-Flash on Hugging Face](https://huggingface.co/zai-org/GLM-5.3-Flash) · [file page](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/main) · [GLM-5.4 docs](https://docs.z.ai/guides/llm/glm-5.4) · [Hugging Face search, zai-org/GLM-5.4](https://huggingface.co/models?search=zai-org%2FGLM-5.4)

**Corrections:** Spot an error? Reply and we'll correct it in this issue and log it in the corrections ledger.

**Next issue:** Subscribe for checkpoint changes, deployment caveats, and test findings as we verify them.

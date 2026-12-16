**Title:** Qwen4-35B-A3B: a breakdown of the 57B safetensors parameter count

Qwen4-35B-A3B has 35B total and 3B active parameters in its main model. Qwen's card also describes a 20B-parameter n-gram embedding and a 2B MTP module. Hugging Face lists 57B parameters in safetensors, and the file page shows 114 GB in 33 shards.

From the index file at revision c93e56b (total_size 113,646,523,896 bytes):

- All 31 mtp.* tensors are in shards 31–33, but those shards also hold main-model tensors (lm_head and embedding in shard 32, several layer 0/1 tensors across 31–33). Skipping those files would skip more than MTP.
- The n-gram embedding is split into 128 internal shards (shard_0 to shard_127) spread across safetensors files 1–11.

The card says the Dec 7 MTP update left main weights unchanged; the [commit diff](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) shows only the README and shards 31–33 changed, sizes identical. No conclusions from me about shard contents.

Same artifact numbers for two other releases (repo size isn't a memory figure):

| Model | HF safetensors | Repo size |
|---|---|---|
| Qwen4-35B-A3B | 57B | 114 GB, 33 shards |
| DeepSeek-V4.1-Flash-1214 | 763B | 510 GB, 48 shards |
| GLM-5.3-Flash | 321B | 328 GB, 62 shards |

I haven't run these checkpoints locally. DeepSeek's Sep 10 launch post says 552B MoE; I found no explanation of how that relates to the 763B in the official sources I checked. Qwen's config records transformers 5.26.0.dev0 and its reference tokenizer needs `trust_remote_code=True`.

If you've loaded Qwen4-35B-A3B:

- Which revision and runtime version, and does it load the MTP and n-gram parts?
- RAM/VRAM, hardware, quant, context length?
- What failed?

Revisions checked Dec 16: Qwen c93e56b, DeepSeek 1589eba, GLM 46a050b.
Sources: Qwen [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B), [file page](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main), [Dec 7 commit e45bb95](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) · DeepSeek [Sep 10 launch post](https://api-docs.deepseek.com/news/news260910/), [DeepSeek-V4.1-Flash-1214 on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [file page](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main) · GLM [GLM-5.3-Flash on Hugging Face](https://huggingface.co/zai-org/GLM-5.3-Flash), [file page](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/main)

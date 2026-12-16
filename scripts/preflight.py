#!/usr/bin/env python3
"""Deployment Preflight v0.2 (China Model Wire, Checkpoint Audit Pack).
Prints checks and unknowns. It does not predict memory use or performance.
Pack data checked Dec 16, 2026."""
import argparse

PACK = {
    "qwen": {"name": "Qwen4-35B-A3B", "repo_gb": 114, "shards": 33, "revision": "c93e56b"},
    "deepseek": {"name": "DeepSeek-V4.1-Flash-1214", "repo_gb": 510, "shards": 48, "revision": "1589eba"},
    "glm": {"name": "GLM-5.3-Flash", "repo_gb": 328, "shards": 62, "revision": "46a050b"},
}
QWEN_LISTED = {"transformers", "vllm", "sglang", "tokenspeed"}


def norm(s):
    return s.lower().replace("-", "").replace(" ", "").replace(".", "")


def show(title, items):
    print(f"\n{title}")
    for i in items:
        print(f"  - {i}")
    if not items:
        print("  - (none)")


def main():
    ap = argparse.ArgumentParser(description="Deployment Preflight v0.2")
    ap.add_argument("--model", required=True, choices=sorted(PACK))
    ap.add_argument("--path", choices=["local", "api"], default="local")
    ap.add_argument("--runtime", default="")
    ap.add_argument("--runtime-version", default="")
    ap.add_argument("--memory-gb", type=float, default=None,
                    help="RAM+VRAM you could dedicate, in GB")
    ap.add_argument("--quant", default="")
    ap.add_argument("--trust-remote-code", choices=["yes", "no"], default=None)
    ap.add_argument("--wants-glm54", action="store_true")
    a = ap.parse_args()
    m = PACK[a.model]
    known, checks, unknown = [], [], []

    known.append(f"Repo: {m['repo_gb']} GB in {m['shards']} shards (Hugging Face file page; revision {m['revision']}).")
    known.append("Repo size is not a memory requirement.")

    if a.path == "api":
        if a.model == "deepseek":
            checks.append("Official docs say the API is served by DeepSeek-V4.1-Flash-1214. API results describe the hosted service, not a local run of the files.")
            unknown.append("Deployment details behind the API.")
        else:
            unknown.append("No API path is covered by this pack for this model.")
    else:
        if a.memory_gb is None:
            unknown.append("Memory not given; nothing to compare against repo size.")
        elif a.memory_gb < m["repo_gb"]:
            checks.append(f"Your stated memory ({a.memory_gb:g} GB) is below the repo size ({m['repo_gb']} GB). That is not a verdict: find out what your runtime and quant actually load.")
        else:
            checks.append(f"Your stated memory ({a.memory_gb:g} GB) is at or above the repo size ({m['repo_gb']} GB). That does not tell you what your runtime, quant and context length need.")
        if not a.runtime:
            unknown.append("Runtime not given; name one and its version before judging support.")
        elif not a.runtime_version:
            unknown.append("Runtime version not given; reports without versions are hard to compare.")
        if not a.quant:
            unknown.append("Quant/format not given.")

        if a.model == "qwen":
            r = norm(a.runtime)
            if r in QWEN_LISTED:
                known.append(f"Qwen lists {a.runtime} as compatible (vendor claim, not tested by us).")
            elif r:
                unknown.append(f"{a.runtime} is not in Qwen's listed set (Transformers, vLLM, SGLang, TokenSpeed); compatibility Unknown.")
            checks.append("Find out how your runtime handles the n-gram embedding (ngram_embedding: 128 internal shards across files 1-11) and the mtp.* tensors (31 tensors, shards 31-33).")
            checks.append("Do not skip shards 31-33 as whole files: per the index they also hold main-model tensors.")
            if a.trust_remote_code == "yes":
                checks.append("Reference tokenizer needs trust_remote_code=True: review the code, pin a revision (c93e56b when checked), isolate the environment.")
            elif a.trust_remote_code == "no":
                unknown.append("The reference tokenizer needs trust_remote_code=True; whether another tokenizer path works is Unknown.")
            else:
                unknown.append("Your trust_remote_code stance is not given.")
            if r == "transformers":
                unknown.append("config.json records transformers_version 5.26.0.dev0; whether a released Transformers version loads this checkpoint is Unknown.")
        elif a.model == "deepseek":
            checks.append("Read the file manifest (48 shards, 510 GB) and config.json against your runtime and hardware.")
            known.append("config.json lists fp8 quantization, fp4 expert dtype, 384 experts with 6 per token (config values only).")
            unknown.append("How the 552B in the Sep 10 launch post relates to the 763B safetensors count is unverified; do not size hardware from either number alone.")
            unknown.append("Whether your runtime supports this config: Unknown.")
        else:
            if a.wants_glm54:
                checks.append("You asked about GLM-5.4: Z.ai docs call it the latest flagship; a Hugging Face search for zai-org/GLM-5.4 returned no results on Dec 16. Testing GLM-5.3-Flash answers a different question.")
            checks.append("Read the file manifest (62 shards, 328 GB) and config.json (Glm5Next, hidden size 4096) against your runtime.")
            unknown.append("Runtime support for Glm5Next: Unknown.")

    print(f"PREFLIGHT {m['name']} | path={a.path} | pack checked Dec 16, 2026")
    show("KNOWN", known)
    show("CHECK BEFORE YOU DOWNLOAD OR LOAD", checks)
    show("UNKNOWN (do not assume)", unknown)
    print("\nSource: Checkpoint Audit Pack v0.2. Hand-read public pages and metadata. No local inference by China Model Wire.")


if __name__ == "__main__":
    main()

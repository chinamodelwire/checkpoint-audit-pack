#!/usr/bin/env python3
"""reproduce.py v0.2.1: recompute Qwen index observations from a raw model.safetensors.index.json.
Results are not hardcoded: expected values live in data/expected.json and are compared only at the end.
Key-matching rules are in RULES (override with --rules-json) and are printed with every run.
total_size in an index is declared metadata. It is recomputed only with --shards-dir, by summing the
tensor byte ranges in each .safetensors header."""
import argparse, json, os, re, struct, sys

RULES = {
    "mtp_regex": r"^mtp\.",
    "ngram_regex": r"ngram_embedding",
    "ngram_shard_regex": r"shard[_.]?(\d+)",
    "lm_head_regex": r"lm_head",
    "embed_exclude_regex": r"ngram_embedding|ple_embedding|patch_embed",
    "layer01_regex": r"(^|\.)layers\.(0|1)\.",
    "shard_file_regex": r"model-(\d+)-of-(\d+)\.safetensors$",
}


def header_total(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in hdr.items() if k != "__metadata__")


def observe(idx, rules, shards_dir=None):
    rx = {k: re.compile(v) for k, v in rules.items()}
    wm = idx["weight_map"]
    num = {}
    for f in set(wm.values()):
        m = rx["shard_file_regex"].search(f)
        num[f] = int(m.group(1)) if m else None
    files = sorted(num)
    fno = lambda k: num[wm[k]]
    mtp = [k for k in wm if rx["mtp_regex"].search(k)]
    ng = [k for k in wm if rx["ngram_regex"].search(k) and not rx["mtp_regex"].search(k)]
    ids = {int(m.group(1)) for k in ng for m in [rx["ngram_shard_regex"].search(k)] if m}
    mtp_files = sorted({fno(k) for k in mtp if fno(k) is not None})
    main_in = [k for k in wm if not rx["mtp_regex"].search(k) and fno(k) in mtp_files]
    head = [k for k in main_in if rx["lm_head_regex"].search(k)]
    emb = [k for k in main_in if "embed_tokens" in k and not rx["embed_exclude_regex"].search(k)]
    lay = [k for k in main_in if rx["layer01_regex"].search(k)]
    obs = {
        "declared_total_size": (idx.get("metadata") or {}).get("total_size"),
        "shard_count": len(files),
        "mtp_tensor_count": len(mtp),
        "mtp_file_numbers": mtp_files,
        "ngram_internal_shard_count": len(ids),
        "ngram_file_numbers": sorted({fno(k) for k in ng if fno(k) is not None}),
        "main_tensors_in_mtp_files": len(main_in),
        "lm_head_and_embed_file_numbers": sorted({fno(k) for k in head + emb}),
        "layer01_file_numbers": sorted({fno(k) for k in lay}),
        "matched_keys": {"lm_head": head[:3], "embed": emb[:3], "layer01": lay[:5]},
    }
    if shards_dir:
        missing = [f for f in files if not os.path.exists(os.path.join(shards_dir, f))]
        obs["missing_shard_files"] = missing
        obs["header_total_size"] = None if missing else sum(header_total(os.path.join(shards_dir, f)) for f in files)
    return obs


def compare(obs, exp):
    rows = []
    add = lambda name, e, o, ok: rows.append((name, e, o, bool(ok)))
    if "total_size" in exp:
        add("total_size", exp["total_size"], obs["declared_total_size"], exp["total_size"] == obs["declared_total_size"])
    if "header_total_size" in obs:
        o = obs["header_total_size"]
        add("declared_vs_header", obs["declared_total_size"], o, o is not None and o == obs["declared_total_size"])
    for key in ("shard_count", "mtp_tensor_count", "mtp_file_numbers", "ngram_internal_shard_count"):
        if key in exp:
            add(key, exp[key], obs[key], exp[key] == obs[key])
    if "ngram_file_numbers_max" in exp:
        f = obs["ngram_file_numbers"]
        add("ngram_file_numbers", f"1..{exp['ngram_file_numbers_max']}", f,
            f and min(f) >= 1 and max(f) <= exp["ngram_file_numbers_max"])
    if "mtp_files_hold_main_tensors" in exp:
        o = obs["main_tensors_in_mtp_files"] > 0
        add("mtp_files_hold_main_tensors", exp["mtp_files_hold_main_tensors"], o, o == exp["mtp_files_hold_main_tensors"])
    if "lm_head_and_embed_file_numbers" in exp:
        o = obs["lm_head_and_embed_file_numbers"]
        add("lm_head_and_embed_file_numbers", exp["lm_head_and_embed_file_numbers"], o, o == exp["lm_head_and_embed_file_numbers"])
    if "layer01_file_numbers_within" in exp:
        o = obs["layer01_file_numbers"]
        add("layer01_file_numbers", f"non-empty subset of {exp['layer01_file_numbers_within']}", o,
            o and set(o) <= set(exp["layer01_file_numbers_within"]))
    return rows


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Recompute Qwen index observations from a raw index file")
    ap.add_argument("--index", required=True)
    ap.add_argument("--expected", default=os.path.join(here, "..", "data", "expected.json"))
    ap.add_argument("--shards-dir")
    ap.add_argument("--rules-json")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    rules = dict(RULES)
    try:
        if a.rules_json:
            with open(a.rules_json, encoding="utf-8") as f:
                rules.update(json.load(f))
        with open(a.index, encoding="utf-8") as f:
            idx = json.load(f)
        with open(a.expected, encoding="utf-8") as f:
            exp = json.load(f)
        obs = observe(idx, rules, a.shards_dir)
    except (OSError, ValueError, KeyError) as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        return 2
    print(f"reproduce.py v0.2.1 | index: {a.index}")
    print("RULES (assumptions about key naming; adjust with --rules-json if the real index differs):")
    for k, v in rules.items():
        print(f"  {k}: {v}")
    print("NOTE: total_size is declared metadata; it is recomputed only with --shards-dir.")
    print("OBSERVED:")
    print(json.dumps(obs, indent=2))
    rows = compare(obs, exp)
    print("CHECKS (expected values come from the expected file: hand-verified, not machine-verified):")
    for n, e, o, ok in rows:
        print(f"  {'PASS' if ok else 'FAIL'} {n}: expected={e} observed={o}")
    bad = [r for r in rows if not r[3]]
    print(f"RESULT: all {len(rows)} checks passed" if not bad else f"RESULT: {len(bad)} of {len(rows)} checks failed")
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(obs, f, indent=2)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

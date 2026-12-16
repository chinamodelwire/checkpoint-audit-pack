"""Synthetic fixtures for reproduce.py tests. Key names are invented for testing the matching logic;
they are NOT the real Qwen index."""
import json, os, struct


def fname(n):
    return f"model-{n:05d}-of-00033.safetensors"


def qwen_like_index(mtp_count=31, ngram_n=128, total=113646523896):
    wm = {}
    for i in range(1, 31):
        wm[f"model.layers.{i + 1}.mlp.weight"] = fname(i)
    for s in range(ngram_n):
        wm[f"model.ngram_embedding.shard_{s}.weight"] = fname(1 + s % 11)
    wm["lm_head.weight"] = fname(32)
    wm["model.embed_tokens.weight"] = fname(32)
    wm["model.layers.0.self_attn.q_proj.weight"] = fname(31)
    wm["model.layers.0.mlp.down_proj.weight"] = fname(32)
    wm["model.layers.1.mlp.up_proj.weight"] = fname(33)
    for i in range(mtp_count):
        wm[f"mtp.block.{i}.weight"] = fname(31 + i % 3)
    return {"metadata": {"total_size": total}, "weight_map": wm}


def write_safetensors(path, tensors):
    hdr, off = {}, 0
    for k, n in tensors.items():
        hdr[k] = {"dtype": "U8", "shape": [n], "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        f.write(b"\0" * off)


def mini(dirpath, declared_total=60):
    os.makedirs(dirpath, exist_ok=True)
    write_safetensors(os.path.join(dirpath, "model-00001-of-00002.safetensors"), {"a": 10, "b": 20})
    write_safetensors(os.path.join(dirpath, "model-00002-of-00002.safetensors"), {"c": 30})
    return {"metadata": {"total_size": declared_total},
            "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00001-of-00002.safetensors",
                           "c": "model-00002-of-00002.safetensors"}}

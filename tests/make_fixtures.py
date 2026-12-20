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


def write_safetensors_typed(path, tensors):
    """tensors: {key: (dtype, shape)}; byte size uses 1 byte/element for I8/F8, 2 for BF16, 4 for F32."""
    width = {"I8": 1, "F8_E4M3": 1, "F8_E8M0": 1, "BF16": 2, "F32": 4}
    hdr, off = {}, 0
    for k, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        hdr[k] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n * width[dtype]]}
        off += n * width[dtype]
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        f.write(b"\0" * off)
    return off


def deepseek_like(dirpath):
    """Two tiny shards exercising every category and counting rule. Returns (expected, total_bytes).
    core: I8 [10] -> 20 params + BF16 [5] -> 5; engram F8_E4M3 [7]; mtp I8 [3] -> 6;
    vision BF16 [4]; E8M0 scales [6] counted separately."""
    os.makedirs(dirpath, exist_ok=True)
    total = write_safetensors_typed(os.path.join(dirpath, "model-00001-of-00002.safetensors"), {
        "layers.0.ffn.experts.0.w1.weight": ("I8", [10]),
        "layers.0.norm.weight": ("BF16", [5]),
        "layers.1.engram.embed.weight": ("F8_E4M3", [7]),
        "layers.1.engram.embed.scale": ("F8_E8M0", [6]),
    })
    total += write_safetensors_typed(os.path.join(dirpath, "model-00002-of-00002.safetensors"), {
        "mtp.0.ffn.experts.0.w1.weight": ("I8", [3]),
        "vision.blocks.0.norm1.weight": ("BF16", [4]),
    })
    expected = {"shard_count": 2, "declared_total_size": total, "core_params": 25,
                "engram_params": 7, "mtp_params": 6, "vision_params": 4,
                "total_params": 42, "e8m0_scale_elements": 6}
    return expected

#!/usr/bin/env python3
"""run_all.py v0.2: runs every check in the pack and writes TEST-REPORT.md.
Usage: python3 tests/run_all.py [PACK_DIR]   (standard library only)
Negative tests mutate a temporary copy of the pack and require the validator or reproduce.py to FAIL."""
import json, os, platform, shutil, subprocess, sys, tempfile

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import make_fixtures as mf

PY = sys.executable
results = []
TMP = tempfile.mkdtemp()


def sh(args, cwd=ROOT):
    p = subprocess.run([PY] + args, capture_output=True, text=True, cwd=cwd)
    return p.returncode, p.stdout + p.stderr


def last(out):
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    return lines[-1] if lines else "(no output)"


def check(tid, what, rc_exp, needle, rc, out):
    ok = rc == rc_exp and needle in out
    results.append((tid, what, f"exit {rc_exp}; output contains '{needle}'",
                    f"exit {rc}; needle {'found' if needle in out else 'NOT found'}; last line: {last(out)}", ok))


def wjson(name, obj):
    path = os.path.join(TMP, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return path


# ---- reproduce.py ----
rep = lambda idx, *more: sh(["scripts/reproduce.py", "--index", idx, *more])

rc, out = rep(wjson("good.json", mf.qwen_like_index()))
check("R-01", "reproduce.py on a synthetic Qwen-like index built to the hand-verified numbers (tests the logic, not the real index)", 0, "RESULT: all 9 checks passed", rc, out)

rc, out = rep(wjson("m30.json", mf.qwen_like_index(mtp_count=30)))
check("R-02", "NEGATIVE: 30 mtp.* tensors instead of 31", 1, "FAIL mtp_tensor_count", rc, out)

rc, out = rep(wjson("n127.json", mf.qwen_like_index(ngram_n=127)))
check("R-03", "NEGATIVE: 127 n-gram internal shards instead of 128", 1, "FAIL ngram_internal_shard_count", rc, out)

rc, out = rep(wjson("ts.json", mf.qwen_like_index(total=113646523897)))
check("R-04", "NEGATIVE: declared total_size off by one", 1, "FAIL total_size", rc, out)

idx = mf.qwen_like_index()
idx["weight_map"]["mtp.block.0.weight"] = mf.fname(30)
rc, out = rep(wjson("mv.json", idx))
check("R-05", "NEGATIVE: one mtp.* tensor moved to shard 30", 1, "FAIL mtp_file_numbers", rc, out)

idx = mf.qwen_like_index()
for k in ("lm_head.weight", "model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
          "model.layers.0.mlp.down_proj.weight", "model.layers.1.mlp.up_proj.weight"):
    idx["weight_map"][k] = mf.fname(1)
rc, out = rep(wjson("noco.json", idx))
check("R-06", "NEGATIVE: main-model tensors removed from the MTP shards (no co-location)", 1, "FAIL mtp_files_hold_main_tensors", rc, out)

mini_dir = os.path.join(TMP, "mini")
mini_idx = wjson("mini.json", mf.mini(mini_dir, 60))
exp60 = wjson("exp60.json", {"total_size": 60, "shard_count": 2})
rc, out = rep(mini_idx, "--shards-dir", mini_dir, "--expected", exp60)
check("R-07", "header-sum recompute on two tiny synthetic safetensors files (declared 60 bytes)", 0, "PASS declared_vs_header", rc, out)

mini_idx61 = wjson("mini61.json", mf.mini(mini_dir, 61))
exp61 = wjson("exp61.json", {"total_size": 61, "shard_count": 2})
rc, out = rep(mini_idx61, "--shards-dir", mini_dir, "--expected", exp61)
check("R-08", "NEGATIVE: declared total_size 61 but headers sum to 60", 1, "FAIL declared_vs_header", rc, out)

empty = os.path.join(TMP, "empty")
os.makedirs(empty)
rc, out = rep(mini_idx, "--shards-dir", empty, "--expected", exp60)
check("R-09", "NEGATIVE: shard files missing from --shards-dir", 1, "FAIL declared_vs_header", rc, out)

rc, out = rep(os.path.join(TMP, "does_not_exist.json"))
check("R-10", "NEGATIVE: index file does not exist", 2, "ERROR", rc, out)

bad = os.path.join(TMP, "bad.json")
with open(bad, "w") as f:
    f.write("{not json")
rc, out = rep(bad)
check("R-11", "NEGATIVE: index file is not valid JSON", 2, "ERROR", rc, out)

ds_dir = os.path.join(TMP, "dsmini")
ds_exp = mf.deepseek_like(ds_dir)
ds_exp_path = wjson("ds_exp.json", ds_exp)
rc, out = sh(["scripts/reproduce.py", "--deepseek-shards-dir", ds_dir, "--expected", ds_exp_path])
check("R-12", "DeepSeek header decomposition on tiny synthetic shards (categories, I8 x2, E8M0 separate)",
      0, "RESULT: all 8 checks passed", rc, out)

ds_bad = dict(ds_exp, core_params=ds_exp["core_params"] + 1)
rc, out = sh(["scripts/reproduce.py", "--deepseek-shards-dir", ds_dir, "--expected", wjson("ds_bad.json", ds_bad)])
check("R-13", "NEGATIVE: DeepSeek core_params off by one", 1, "FAIL core_params", rc, out)

# ---- validate.py on the real pack ----
rc, out = sh(["scripts/validate.py"])
check("V-01", "validate.py on the pack as shipped", 0, "VALIDATION OK", rc, out)


# ---- negative validation: mutate a temporary copy ----
def edit(dst, rel, old, new):
    p = os.path.join(dst, *rel.split("/"))
    s = open(p, encoding="utf-8").read()
    assert old in s, f"mutation target not found in {rel}: {old[:30]}"
    open(p, "w", encoding="utf-8").write(s.replace(old, new, 1))


def edit_line(dst, rel, prefix, old, new):
    p = os.path.join(dst, *rel.split("/"))
    lines = open(p, encoding="utf-8").read().split("\n")
    for i, l in enumerate(lines):
        if l.startswith(prefix):
            assert old in l, f"mutation target not found on line {prefix}"
            lines[i] = l.replace(old, new, 1)
            break
    else:
        raise AssertionError(f"line {prefix} not found in {rel}")
    open(p, "w", encoding="utf-8").write("\n".join(lines))


def append(dst, rel, text):
    with open(os.path.join(dst, *rel.split("/")), "a", encoding="utf-8") as f:
        f.write(text)


MUTATIONS = [
    ("V-02", "NEGATIVE: duplicate evidence id", lambda d: edit(d, "data/evidence.csv", "\nE-002,", "\nE-001,"), "duplicate evidence id: E-001"),
    ("V-03", "NEGATIVE: DeepSeek evidence row cites a revision other than the registry's", lambda d: edit_line(d, "data/evidence.csv", "E-016,", ",1589eba,", ",1589ebb,"), "revision mismatch"),
    ("V-04", "NEGATIVE: registry revision for Qwen disagrees with evidence rows", lambda d: edit_line(d, "data/model_registry.csv", "Qwen4-35B-A3B,", ",c93e56b,", ",c93e56c,"), "revision mismatch"),
    ("V-05", "NEGATIVE: a modified shard records different sizes before and after", lambda d: edit_line(d, "data/qwen_shard_diff.csv", "e45bb95,2026-12-07 12:22 GMT,model-00032", ",3983571640,3983571640,", ",3983571640,3983571641,"), "shard size differs before/after"),
    ("V-06", "NEGATIVE: shard number beyond 33", lambda d: edit(d, "data/qwen_shard_diff.csv", "model-00033-of-00033", "model-00034-of-00033"), "out of range"),
    ("V-07", "NEGATIVE: tensor_mapping MTP count changed to 30", lambda d: edit(d, "data/tensor_mapping.csv", "31 tensors", "30 tensors"), "tensor_mapping count mismatch: MTP"),
    ("V-08", "NEGATIVE: expected.json MTP count changed (cross-file consistency)", lambda d: edit(d, "data/expected.json", '"mtp_tensor_count": 31', '"mtp_tensor_count": 30'), "tensor_mapping count mismatch"),
    ("V-09", "NEGATIVE: claims_map cites an evidence id that does not exist", lambda d: append(d, "data/claims_map.csv", 'X-01,sample,"has 35B total and 3B active parameters",E-099\n'), "unknown evidence id E-099"),
    ("V-10", "NEGATIVE: claims_map fragment that is not in the draft", lambda d: edit(d, "data/claims_map.csv", "has 35B total and 3B active parameters\",E-001\nS-02", "has 36B total and 3B active parameters\",E-001\nS-02"), "fragment not found"),
    ("V-11", "NEGATIVE: draft gains a number that no claim covers", lambda d: append(d, "drafts/reddit.md", "\nA 999B model.\n"), "number not covered by claims_map [reddit]: 999B"),
    ("V-12", "NEGATIVE: duplicate correction id", lambda d: edit(d, "corrections.md", "| C-002 |", "| C-001 |"), "duplicate correction id: C-001"),
    ("V-13", "NEGATIVE: the deleted DeepSeek figure reappears in README.md", lambda d: append(d, "README.md", "\nDeepSeek 753B total, 36B active.\n"), "forbidden string F1"),
    ("V-14", "NEGATIVE: an unfinished marker appears in README.md", lambda d: append(d, "README.md", "\nTBD\n"), "unfinished marker"),
    ("V-15", "NEGATIVE: evidence level L3 (the pack claims none)", lambda d: edit_line(d, "data/evidence.csv", "E-001,", ",L1,", ",L3,"), "bad level"),
    ("V-16", "NEGATIVE: unknown url_status value", lambda d: edit_line(d, "data/evidence.csv", "E-017,", ",human-checked,", ",looks-fine,"), "bad url_status"),
    ("V-17", "NEGATIVE: watch baseline revision disagrees with registry", lambda d: edit(d, "data/model_watch_baseline.csv", "1589eba (Dec 14)", "1589ebb (Dec 14)"), "revision mismatch: watch baseline"),
    ("V-18", "NEGATIVE: manifest lists a file that does not exist", lambda d: append(d, "ARTIFACT-MANIFEST.md", "\n| `scripts/missing.py` | not real | none |\n"), "manifest lists a file that does not exist"),
    ("V-20", "NEGATIVE: evidence row cited nowhere (sole E-008 citation removed)",
     lambda d: edit(d, "REPRODUCE.md", "| E-008 |", "| revision note |"), "not cited by any drafted claim or pack document"),
    ("V-19", "NEGATIVE: evidence row with an L2 level but empty limitation", lambda d: edit_line(d, "data/evidence.csv", "E-004,", ",Repo size is not VRAM", ","), "L2 row without limitation"),
]
for tid, what, fn, needle in MUTATIONS:
    dst = os.path.join(tempfile.mkdtemp(dir=TMP), "pack")
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns("__pycache__", "TEST-REPORT.md", "SHA256SUMS"))
    fn(dst)
    rc, out = sh([os.path.join(dst, "scripts", "validate.py"), dst], cwd=dst)
    check(tid, what, 1, needle, rc, out)

# ---- preflight tests ----
rc, out = sh(["-m", "unittest", "discover", "-s", "tests", "-p", "test_preflight.py", "-v"])
check("P-01", "preflight assertion tests, positive and negative (unittest, includes exit-code 2 argument errors)", 0, "OK", rc, out)
ran = [l for l in out.splitlines() if l.startswith("Ran ")]

# ---- visuals ----
rc, out = sh(["scripts/check_visuals.py"])
check("VIS-01", "static visual check: XML, 390 px viewBox, font sizes, overflow estimate, contrast >= 4.5", 0, "VISUAL CHECK OK", rc, out)

# ---- report ----
passed = sum(1 for r in results if r[4])
lines = ["# TEST-REPORT", "",
         f"Generated by `python3 tests/run_all.py`. Python {platform.python_version()} on {platform.system()}. The container clock is not recorded.", "",
         f"**Result: {passed} of {len(results)} checks behaved as expected.** "
         + (ran[0] + " in P-01. " if ran else "")
         + "Every row marked NEGATIVE is a case that must fail; the row passes only when it fails in the stated way.", "",
         "| ID | What is tested | Expected | Actual | Result |", "|---|---|---|---|---|"]
for tid, what, exp, act, ok in results:
    lines.append(f"| {tid} | {what} | {exp} | {act.replace('|', '/')} | {'PASS' if ok else 'FAIL'} |")
lines += ["", "## What these tests do not show", "",
          "- `reproduce.py` was run against the live Qwen index at revision c93e56b on Dec 17 and again on Dec 19, 2026: all 9 checks passed both times. The index fixtures here are still synthetic, with invented key names; R-01 tests the logic offline.",
          "- The default key-matching rules matched the live Qwen index at c93e56b. If a later revision renames keys, run with `--rules-json` (see REPRODUCE.md).",
          "- Header-sum recompute (R-07 to R-09) was tested on two tiny synthetic files only; the Qwen shards were not downloaded. The DeepSeek decomposition (R-12, R-13) is synthetic here, but `--deepseek-live` was run against all 48 live shard headers at revision 1589eba on Dec 19, 2026: all 8 checks passed, header bytes equal to the index total_size.",
          "- Evidence values come from hand verification by the editor on Dec 16, 2026, plus the Dec 19, 2026 live header run recorded as E-029. Nothing in this test suite re-fetches Hugging Face or the DeepSeek and Z.ai docs.",
          "- No model was downloaded or run. No runtime behavior is tested.",
          "- SVG checks are static estimates; nothing was rendered by this script.", ""]
with open(os.path.join(ROOT, "TEST-REPORT.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
shutil.rmtree(TMP, ignore_errors=True)
print(f"{passed} of {len(results)} checks behaved as expected")
for tid, what, exp, act, ok in results:
    if not ok:
        print(f"UNEXPECTED {tid}: {what}\n  expected: {exp}\n  actual:   {act}")
sys.exit(0 if passed == len(results) else 1)

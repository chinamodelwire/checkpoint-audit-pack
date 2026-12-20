#!/usr/bin/env python3
"""validate.py v0.2: semantic checks for the Checkpoint Audit Pack. Usage: python3 scripts/validate.py [PACK_DIR]"""
import csv, datetime, json, os, re, sys

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
errors, warns, n = [], [], [0]


def P(rel):
    return os.path.join(ROOT, *rel.split("/"))


def chk(cond, msg):
    n[0] += 1
    if not cond:
        errors.append(msg)


def is_date(s):
    try:
        datetime.date.fromisoformat(s[:10])
        return True
    except ValueError:
        return False


def load(rel, cols):
    if not os.path.exists(P(rel)):
        chk(False, f"missing file: {rel}")
        return []
    with open(P(rel), newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        chk(r.fieldnames == cols.split(","), f"{rel}: unexpected columns {r.fieldnames}")
        return list(r)


REV = re.compile(r"^[0-9a-f]{7}$")
REPO_RX = re.compile(r"huggingface\.co/(Qwen/Qwen4-35B-A3B|deepseek-ai/DeepSeek-V4\.1-Flash-1214|zai-org/GLM-5\.3-Flash)(/|$)")
MODEL_REPO = {"Qwen4-35B-A3B": "Qwen/Qwen4-35B-A3B", "DeepSeek-V4.1-Flash-1214": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
              "GLM-5.3-Flash": "zai-org/GLM-5.3-Flash"}
LEVELS = {"L1", "L2", "L1/L2", "n/a"}
URLST = {"editor-provided", "human-checked", "file within repo", "n/a"}

reg = load("data/model_registry.csv", "model_id,hf_repo,revision_checked,revision_date,license_label,license_file,modalities_label,nominal_context,published_architecture,architecture_source,hf_safetensors_params,repo_size,shards,field_status,last_checked")
ev = load("data/evidence.csv", "id,claim,value,source,url,url_status,revision,checked,level,limitation")
diff = load("data/qwen_shard_diff.csv", "commit,commit_time,file,change_status,size_bytes_before,size_bytes_after,note")
tm = load("data/tensor_mapping.csv", "component,key_pattern_in_index,location,count,evidence,revision,limitation")
wb = load("data/model_watch_baseline.csv", "model,watch_item,source,baseline_value,baseline_status,change_trigger")
cm = load("data/claims_map.csv", "claim_id,channel,text_fragment,evidence_ids")
try:
    with open(P("data/expected.json"), encoding="utf-8") as f:
        exp = json.load(f)
except (OSError, ValueError) as e:
    print(f"VALIDATION FAILED: cannot read data/expected.json: {e}")
    sys.exit(1)

# registry
repo_rev = {}
for r in reg:
    repo = MODEL_REPO.get(r["model_id"])
    chk(repo is not None, f"registry: unknown model_id {r['model_id']}")
    if not repo:
        continue
    repo_rev[repo] = r["revision_checked"]
    chk(REV.match(r["revision_checked"]) is not None, f"registry {r['model_id']}: bad revision {r['revision_checked']}")
    chk(is_date(r["revision_date"]) and is_date(r["last_checked"]), f"registry {r['model_id']}: bad date")
    chk(r["shards"].isdigit(), f"registry {r['model_id']}: shards not an integer")
    chk(r["repo_size"].endswith(" GB") and r["hf_safetensors_params"].endswith("B"), f"registry {r['model_id']}: bad size or params format")
    chk(r["hf_repo"].endswith(repo), f"registry {r['model_id']}: hf_repo does not match model_id")
    values = " || ".join(e["value"] for e in ev)
    chk(r["hf_safetensors_params"] in values, f"registry {r['model_id']}: params {r['hf_safetensors_params']} not covered by evidence.csv")
    chk(r["repo_size"] in values, f"registry {r['model_id']}: repo size {r['repo_size']} not covered by evidence.csv")
    if r["license_file"].startswith("present"):
        short = r["model_id"].split("-")[0]
        chk(any("LICENSE" in e["claim"] and short in e["claim"] for e in ev), f"registry {r['model_id']}: LICENSE file claimed but no evidence row")
    if r["model_id"] == "Qwen4-35B-A3B":
        chk(r["shards"] == str(exp["shard_count"]), "registry: Qwen shards differ from expected.json shard_count")

# evidence
ids = [e["id"] for e in ev]
for d in sorted({i for i in ids if ids.count(i) > 1}):
    chk(False, f"duplicate evidence id: {d}")
chk(ids == [f"E-{i:03d}" for i in range(1, len(ids) + 1)], "evidence ids are not E-001..E-nnn in order")
qwen_commits = {r["commit"] for r in diff}
for e in ev:
    i = e["id"]
    chk(e["level"] in LEVELS, f"{i}: bad level {e['level']}")
    chk(is_date(e["checked"]), f"{i}: bad checked date")
    chk(e["url_status"] in URLST, f"{i}: bad url_status {e['url_status']}")
    for u in [x.strip() for x in e["url"].split(" | ")]:
        chk(u in ("n/a", "Unknown") or u.startswith("https://"), f"{i}: bad url {u}")
    chk(e["revision"] in ("n/a", "Unknown") or REV.match(e["revision"]) is not None, f"{i}: bad revision {e['revision']}")
    m = REPO_RX.search(e["url"])
    if m:
        allowed = {repo_rev.get(m.group(1))} | (qwen_commits if m.group(1).startswith("Qwen/") else set())
        chk(e["revision"] in allowed, f"{i}: revision mismatch: {e['revision']} not in {sorted(x for x in allowed if x)}")
    if e["level"] in ("L2", "L1/L2"):
        chk(bool(e["limitation"].strip()), f"{i}: L2 row without limitation")

# shard diff
for r in diff:
    chk(REV.match(r["commit"]) is not None, f"shard_diff: bad commit {r['commit']}")
    for k in ("size_bytes_before", "size_bytes_after"):
        chk(r[k].isdigit() or r[k] in ("Unknown", "n/a"), f"shard_diff: bad {k} for {r['file']}")
    if r["file"].endswith(".safetensors"):
        m = re.match(r"model-(\d{5})-of-00033\.safetensors$", r["file"])
        chk(m is not None and 1 <= int(m.group(1)) <= 33, f"shard_diff: shard file name or number out of range: {r['file']}")
        if r["change_status"] == "modified":
            chk(r["size_bytes_before"] == r["size_bytes_after"], f"shard size differs before/after for {r['file']} (rows record identical sizes)")

# tensor mapping
for r in tm:
    if re.search(r"shard|files", r["location"]) and ".json" not in r["location"]:
        nums = [int(x) for x in re.findall(r"\d+", r["location"])]
        chk(all(1 <= x <= 33 for x in nums), f"tensor_mapping: shard number out of range in '{r['location']}'")
    if r["component"] == "MTP":
        m = re.match(r"(\d+) tensors", r["count"])
        chk(m is not None and int(m.group(1)) == exp["mtp_tensor_count"], f"tensor_mapping count mismatch: MTP '{r['count']}'")
    if r["component"] == "N-gram embedding":
        m = re.match(r"(\d+) internal shards", r["count"])
        chk(m is not None and int(m.group(1)) == exp["ngram_internal_shard_count"], f"tensor_mapping count mismatch: n-gram '{r['count']}'")
    if r["component"] == "Index metadata":
        chk(re.sub(r"\D", "", r["count"]) == str(exp["total_size"]), f"tensor_mapping count mismatch: total_size '{r['count']}'")

# watch baseline
for r in wb:
    chk(all(v.strip() for v in r.values()), f"watch baseline: empty field in {r['model']} / {r['watch_item']}")
    repo = MODEL_REPO.get(r["model"])
    if r["watch_item"] == "HF revision" and repo:
        chk(r["baseline_value"].startswith(repo_rev.get(repo, "?")), f"revision mismatch: watch baseline for {r['model']} is {r['baseline_value']}")

# corrections
if os.path.exists(P("corrections.md")):
    with open(P("corrections.md"), encoding="utf-8") as f:
        txt = f.read()
    cids = re.findall(r"^\| (C-\d{3}) \|", txt, re.M)
    for d in sorted({c for c in cids if cids.count(c) > 1}):
        chk(False, f"duplicate correction id: {d}")
    chk(cids == [f"C-{i:03d}" for i in range(1, len(cids) + 1)], "correction ids are not sequential")
    for line in re.findall(r"^\| C-\d{3} .*$", txt, re.M):
        chk(len(line.strip().strip("|").split("|")) == 5, f"corrections row has wrong column count: {line[:30]}")
else:
    chk(False, "missing file: corrections.md")

# claims map and drafts
evset = set(ids)
drafts = {}
for ch in sorted({r["channel"] for r in cm}):
    if os.path.exists(P(f"drafts/{ch}.md")):
        with open(P(f"drafts/{ch}.md"), encoding="utf-8") as f:
            drafts[ch] = f.read()
    else:
        chk(False, f"missing file: drafts/{ch}.md")
for r in cm:
    for i in r["evidence_ids"].split(";"):
        chk(i in evset, f"{r['claim_id']}: unknown evidence id {i}")
    chk(r["text_fragment"] in drafts.get(r["channel"], ""), f"{r['claim_id']}: fragment not found in drafts/{r['channel']}.md")
TOK = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s?(?:B|GB|bytes)\b")
for ch, text in drafts.items():
    body = re.sub(r"\]\(https?://[^)]*\)", "]", text)
    body = "\n".join(l for l in body.splitlines() if not l.lstrip("*_ ").lower().startswith(("sources", "evidence status", "revisions checked")))
    frags = [r["text_fragment"] for r in cm if r["channel"] == ch]
    for tok in sorted(set(TOK.findall(body))):
        chk(any(tok in f for f in frags), f"number not covered by claims_map [{ch}]: {tok}")
# An evidence row counts as used when a drafted claim cites it (claims_map.csv) or a pack
# document cites it by id (hand-check table, watch rules, scope notes; corrections.md does
# not count, it mentions ids historically). Rows cited nowhere
# are dead weight in the ledger, so they are an error, not a warning.
used = {i for r in cm for i in r["evidence_ids"].split(";")}
for rel in ("README.md", "REPRODUCE.md", "WATCH-RULES.md", "visuals/README.md"):
    if os.path.exists(P(rel)):
        with open(P(rel), encoding="utf-8") as f:
            used |= set(re.findall(r"\bE-\d{3}\b", f.read()))
unused = [i for i in ids if i not in used]
chk(not unused, "evidence rows not cited by any drafted claim or pack document: " + ", ".join(unused))

# manifest
if os.path.exists(P("ARTIFACT-MANIFEST.md")):
    with open(P("ARTIFACT-MANIFEST.md"), encoding="utf-8") as f:
        for p in re.findall(r"^\| `([^`]+)` \|", f.read(), re.M):
            if p not in ("TEST-REPORT.md", "SHA256SUMS"):
                chk(os.path.exists(P(p)), f"manifest lists a file that does not exist: {p}")

# required files, forbidden strings, unfinished markers
for rel in ("README.md", "REPRODUCE.md", "WATCH-RULES.md", "ARTIFACT-MANIFEST.md", "corrections.md",
            "scripts/preflight.py", "scripts/reproduce.py", "scripts/validate.py", "scripts/build_visuals.py", "scripts/check_visuals.py",
            "tests/make_fixtures.py", "tests/test_preflight.py", "tests/run_all.py",
            "visuals/visual1_four_numbers.svg", "visuals/visual2_where_pieces_sit.svg", "visuals/README.md"):
    chk(os.path.exists(P(rel)), f"missing file: {rel}")
FORBIDDEN = {"F1": re.compile(r"753\s?B"), "F2": re.compile(r"36\s?B\s+active", re.I)}
MARKERS = re.compile(r"\b(TBD|TODO|FIXME|placeholder|to be added|link to add|lorem ipsum)\b", re.I)
for base, dirs, files in os.walk(ROOT):
    rel_base = os.path.relpath(base, ROOT)
    if rel_base.split(os.sep)[0] in ("scripts", "tests", "__pycache__"):
        continue
    for fn in files:
        if not fn.endswith((".md", ".csv", ".json", ".svg")):
            continue
        rel = os.path.normpath(os.path.join(rel_base, fn))
        with open(os.path.join(base, fn), encoding="utf-8") as f:
            text = f.read()
        for fid, rx in FORBIDDEN.items():
            chk(not rx.search(text), f"forbidden string {fid} in {rel}")
        chk(not MARKERS.search(text), f"unfinished marker in {rel}")

print(f"validate.py v0.2 | pack: {ROOT}")
for w in warns:
    print(f"WARN: {w}")
if errors:
    print(f"VALIDATION FAILED: {len(errors)} error(s) in {n[0]} checks")
    for e in errors:
        print(f"  ERROR: {e}")
    sys.exit(1)
print(f"VALIDATION OK: {n[0]} checks, 0 errors, {len(warns)} warning(s)")

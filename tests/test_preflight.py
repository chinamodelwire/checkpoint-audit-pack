import csv, importlib.util, os, subprocess, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SCRIPT = os.path.join(ROOT, "scripts", "preflight.py")


def run(*args):
    p = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


class Preflight(unittest.TestCase):
    def test_qwen_listed_runtime(self):
        rc, out = run("--model", "qwen", "--runtime", "vLLM", "--runtime-version", "X", "--memory-gb", "64", "--quant", "Q4", "--trust-remote-code", "yes")
        self.assertEqual(rc, 0)
        self.assertIn("Qwen lists vLLM as compatible (vendor claim, not tested by us)", out)
        self.assertIn("below the repo size (114 GB)", out)
        self.assertIn("review the code, pin a revision (c93e56b when checked)", out)
        self.assertNotIn("not in Qwen's listed set", out)

    def test_qwen_runtime_name_is_normalised(self):
        rc, out = run("--model", "qwen", "--runtime", "SG-Lang", "--runtime-version", "X")
        self.assertEqual(rc, 0)
        self.assertIn("Qwen lists SG-Lang as compatible", out)

    def test_qwen_unlisted_runtime_is_unknown_not_compatible(self):
        rc, out = run("--model", "qwen", "--runtime", "llama.cpp")
        self.assertEqual(rc, 0)
        self.assertIn("llama.cpp is not in Qwen's listed set", out)
        self.assertNotIn("compatible (vendor claim", out)
        self.assertNotIn("llama.cpp compatible", out)

    def test_qwen_mapping_checks_always_present(self):
        rc, out = run("--model", "qwen")
        self.assertIn("31 tensors, shards 31-33", out)
        self.assertIn("Do not skip shards 31-33 as whole files", out)
        self.assertIn("128 internal shards across files 1-11", out)

    def test_qwen_transformers_dev_version_flag(self):
        rc, out = run("--model", "qwen", "--runtime", "transformers", "--runtime-version", "X")
        self.assertIn("5.26.0.dev0", out)

    def test_qwen_tokenizer_branches(self):
        _, yes = run("--model", "qwen", "--trust-remote-code", "yes")
        _, no = run("--model", "qwen", "--trust-remote-code", "no")
        _, none = run("--model", "qwen")
        self.assertIn("isolate the environment", yes)
        self.assertIn("another tokenizer path works is Unknown", no)
        self.assertIn("stance is not given", none)

    def test_memory_equal_to_repo_size(self):
        _, out = run("--model", "qwen", "--memory-gb", "114")
        self.assertIn("at or above the repo size (114 GB)", out)
        self.assertIn("does not tell you what your runtime", out)

    def test_deepseek_api_branch(self):
        rc, out = run("--model", "deepseek", "--path", "api")
        self.assertEqual(rc, 0)
        self.assertIn("served by DeepSeek-V4.1-Flash-1214", out)
        self.assertIn("not a local run", out)
        self.assertIn("revision 1589eba", out)

    def test_deepseek_local_branch(self):
        _, out = run("--model", "deepseek", "--memory-gb", "600")
        self.assertIn("at or above the repo size (510 GB)", out)
        self.assertIn("do not size hardware from either number alone", out)
        self.assertIn("fp8 quantization, fp4 expert dtype", out)

    def test_glm_branches(self):
        _, out = run("--model", "glm", "--wants-glm54")
        self.assertIn("returned no results on Dec 16", out)
        self.assertIn("revision 46a050b", out)
        _, plain = run("--model", "glm")
        self.assertNotIn("You asked about GLM-5.4", plain)

    def test_api_path_for_models_without_api_coverage(self):
        _, out = run("--model", "qwen", "--path", "api")
        self.assertIn("No API path is covered by this pack", out)

    def test_no_verdict_language(self):
        for args in (("--model", "qwen"), ("--model", "deepseek"), ("--model", "glm", "--wants-glm54")):
            _, out = run(*args)
            for word in ("SHIP", "TEST IF", "SKIP", "recommend"):
                self.assertNotIn(word, out)

    def test_bad_arguments_exit_2(self):
        self.assertEqual(run()[0], 2)
        self.assertEqual(run("--model", "foo")[0], 2)
        self.assertEqual(run("--model", "qwen", "--path", "cloud")[0], 2)
        self.assertEqual(run("--model", "qwen", "--memory-gb", "lots")[0], 2)

    def test_pack_constants_match_registry(self):
        spec = importlib.util.spec_from_file_location("preflight", SCRIPT)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        key = {"Qwen4-35B-A3B": "qwen", "DeepSeek-V4.1-Flash-1214": "deepseek", "GLM-5.3-Flash": "glm"}
        with open(os.path.join(ROOT, "data", "model_registry.csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = key[r["model_id"]]
                self.assertEqual(m.PACK[k]["repo_gb"], int(r["repo_size"].split()[0]))
                self.assertEqual(m.PACK[k]["shards"], int(r["shards"]))
                self.assertEqual(m.PACK[k]["revision"], r["revision_checked"])


if __name__ == "__main__":
    unittest.main()

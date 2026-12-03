#!/usr/bin/env python3
"""Can this vLLM tag load a given Hugging Face model, and what does its config need?

  python tools/qwen4_readiness.py Qwen/Qwen3.8-Flash-Next            # default tag v0.34.0
  python tools/qwen4_readiness.py Qwen/Qwen4-27B --tag main

Reads config.json from the Hub and vllm/model_executor/models/registry.py from GitHub (stdlib only, no GPU),
then reports: is the architecture registered, which layer kinds the model mixes, and which config keys are new
compared with Qwen3.8-27B (the model we serve now). It does not prove the XPU kernels exist for those layers;
that still needs a capsule on the B70.
"""
import json
import re
import sys
import urllib.request

BASELINE = "Qwen/Qwen3.8-27B"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:132.0) Gecko/20100101 Firefox/132.0"}), timeout=30) as r:
        return r.read().decode()


def config(repo):
    c = json.loads(get(f"https://huggingface.co/{repo}/raw/main/config.json"))
    return c, c.get("text_config", c)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    repo = args[0]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "v0.34.0"
    top, text = config(repo)
    _, base = config(BASELINE)
    archs = top.get("architectures", [])
    reg = get(f"https://raw.githubusercontent.com/vllm-project/vllm/{tag}/vllm/model_executor/models/registry.py")
    print(f"{repo}: model_type={top.get('model_type')} architectures={archs}")
    for a in archs:
        print(f"  vllm {tag} registry: {a} -> {'REGISTERED' if re.search(rf'\"{a}\"', reg) else 'MISSING'}")
    kinds = sorted(set(text.get("layer_types", [])))
    print(f"  layers={text.get('num_hidden_layers')} kinds={kinds} ctx={text.get('max_position_embeddings')}")
    print(f"  experts={text.get('num_experts')} active={text.get('num_experts_per_tok')} mtp_layers={text.get('mtp_num_hidden_layers')}")
    new = sorted(set(text) - set(base))
    print(f"  config keys not in {BASELINE} ({len(new)}): {', '.join(new)}")
    print("  each new key family (indexer_*, ngram_*, ple_*, hc_*) is a layer type the XPU kernels must cover; check vllm-xpu-kernels")


main()

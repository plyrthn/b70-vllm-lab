# Qwen4 prep

State as of 2026-12-03. Qwen4-Max is API-only. The open preview is `Qwen/Qwen3.8-Flash-Next`, which is already on the
Qwen4 architecture. Run `python tools/qwen4_readiness.py <hf repo> [--tag <vllm tag>]` the day real weights appear.

## What the preview tells us

| | Qwen3.8-27B (what we serve) | Qwen3.8-Flash-Next (Qwen4 arch preview) |
|---|---|---|
| architecture | `Qwen3_5ForConditionalGeneration` (`qwen3_5`) | `Qwen4ExpForConditionalGeneration` (`qwen4_exp`) |
| layers | 64, linear attention + full attention | 48, linear attention + full attention |
| experts | dense | 512, 10 active per token, plus a shared expert |
| MTP | 1 layer | 1 layer |
| context | 262144 | 262144 |
| new config keys | | `indexer_*` (sparse attention), `ngram_*` (n-gram embedding), `ple_*`, `hc_*`, `heads_per_ngram` |

vLLM v0.34.0 already registers `Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration` and `Qwen4ExpMTP`. Registered is not the same as
working on XPU: the sparse indexer, n-gram embedding and the MoE path each need a kernel that vllm-xpu-kernels may not have.
A 27B open Qwen4 may be dense or MoE; we do not know yet. If it matches Flash-Next, a 3.8 setup is not a drop-in.

## Checklist when weights land

1. `tools/qwen4_readiness.py` on the repo: architecture registered? any config keys the baseline lacks?
2. Build the target stack from ENVIRONMENT.md in a fresh venv and confirm `current_platform` resolves to xpu.
3. Smoke load at a small context, then at the production context. Record the KV cache size and the gmu that fits.
4. Capsule per new layer family (indexer, n-gram embedding, MoE routing): run alone, check outputs are finite and match a CPU reference.
5. Quality: run the long-context loop checks (`tools/loopcheck.py` on long generations) and a needle test near the top of the context.
6. Speculative decoding last. F-017 and F-018 are why: compare MTP on and off before trusting it.

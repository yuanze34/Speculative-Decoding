# HeteroSpec Prototype

This is a small Python prototype for **Heterogeneous Speculative Decoding**. It models the research idea where an iGPU runs low-cost draft work and a dGPU runs target-model verification.

The default backend is a deterministic mock backend, so the scheduler and metrics run without installing model libraries. The code is structured so real backends can replace `MockDraftModel` and `MockTargetModel` later.

## What It Demonstrates

- Draft stage and verify stage are separate runtime components.
- `FixedScheduler` is the fixed-k baseline.
- `AdaptiveScheduler` chooses speculation depth online from recent acceptance rate, latency, and energy estimates.
- Per-round metrics include depth, accepted tokens, rejection count, latency, and energy.
- The mock backend simulates iGPU-like draft latency/power and dGPU-like verifier latency/power.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m heterospec.cli --scheduler adaptive --max-new-tokens 96 --csv runs/adaptive_rounds.csv --show-text
```

If Windows opens the Microsoft Store or reports that Python was not found, install Python 3.10+ first or disable the Windows `python.exe` execution alias in Settings, then reopen the terminal.

Compare fixed-depth baselines against adaptive scheduling:

```powershell
python scripts/compare_schedulers.py --out runs/compare.csv
```

Run one fixed-k baseline:

```powershell
python -m heterospec.cli --scheduler fixed --fixed-depth 4 --max-new-tokens 96 --csv runs/fixed4_rounds.csv
```

## Intel OpenVINO Server Path

The first real heterogeneous target for this prototype is an Intel server where OpenVINO reports:

```text
GPU.0 => Intel integrated graphics / iGPU draft candidate
GPU.1 => Intel Arc / dGPU verifier candidate
NPU   => optional future low-power candidate
```

Install the Intel probe dependency and check device mapping:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[intel]'
python scripts/probe_openvino_devices.py
```

The expected first mapping is:

```text
draft_device: GPU.0
verify_device: GPU.1
```

After this probe succeeds, the next backend step is to bind a small draft model to `GPU.0` and a larger verifier model to `GPU.1` while keeping `HeteroSpecRuntime`, `AdaptiveScheduler`, and CSV reporting unchanged.

## Prototype Architecture

```text
HeteroSpecRuntime
├── DraftEngine.propose(context, depth)       # iGPU-side draft work
├── VerifyEngine.verify(context, tokens)      # dGPU-side target verification
├── Scheduler.choose(step, context_tokens)    # fixed-k or adaptive policy
└── Scheduler.observe(round_stats)            # online feedback loop
```

The adaptive scheduler scores candidate depths with a simple latency-energy objective:

```text
score(k) = expected_accepted_tokens(k) / (predicted_latency(k) + alpha * predicted_energy(k))
```

This is intentionally compact. It gives you a clear place to replace the estimator with UCB, Thompson sampling, a learned predictor, or a hardware-specific cost model.

## Mapping to the Paper Idea

- **Contribution 1: heterogeneous runtime**
  `DraftEngine` and `VerifyEngine` are independent. A real implementation can bind draft to OpenVINO/DirectML on iGPU and verifier to CUDA/TensorRT/vLLM on dGPU.

- **Contribution 2: adaptive scheduler**
  `AdaptiveScheduler` dynamically changes k instead of using a fixed speculation depth.

- **Contribution 3: energy-latency evaluation hooks**
  `RoundStats` and CSV export provide per-token/round traces for plotting acceptance rate, selected k, latency breakdown, and energy per token.

## Next Backend Step

For a real local heterogeneous experiment, keep the same interfaces and implement:

```text
iGPU draft:  OpenVINO or ONNX Runtime DirectML small model
dGPU verify: llama.cpp CUDA, vLLM, TensorRT-LLM, or Transformers CUDA
transfer:    token IDs only; do not move KV cache between devices
```

The most important real-system rule is to keep cross-device traffic tiny: pass drafted token IDs from draft to verifier, then pass back accepted length and one correction/bonus token.

The included mock backend is for scheduler and measurement development. It deliberately simulates iGPU/dGPU latency and power so experiments are reproducible without model dependencies. It is not a model-quality benchmark.

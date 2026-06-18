# HeteroSpec Validation Plan

This plan explains how to validate the prototype before real iGPU+dGPU integration, and what code should remain stable when switching from CPU/mock execution to heterogeneous hardware.

## Key Principle

Keep the speculative decoding runtime hardware-agnostic:

```text
HeteroSpecRuntime
├── DraftEngine.propose(context, depth)
├── VerifyEngine.verify(context, drafted_tokens)
└── Scheduler.choose / observe
```

Only backend implementations should change. The runtime, scheduler, reporting, and experiment scripts should not need major rewrites.

## Stage 0: Mock Validation

Goal: verify algorithmic correctness and metrics plumbing without model dependencies.

Run:

```powershell
python -m heterospec.cli --scheduler adaptive --max-new-tokens 96 --csv runs/adaptive_rounds.csv
python -m heterospec.cli --scheduler fixed --fixed-depth 4 --max-new-tokens 96 --csv runs/fixed4_rounds.csv
python scripts/compare_schedulers.py --out runs/compare.csv
```

Check:

```text
1. CSV contains one row per decoding round.
2. accepted <= drafted for every round.
3. adaptive scheduler changes depth over time.
4. acceptance_rate, latency_s, tokens_per_second, energy_per_token_j are nonzero and reasonable.
```

This stage does not prove real acceleration. It proves the control loop and measurement path work.

## Stage 1: CPU Draft + dGPU Verify

Goal: run real target LLM verification on dGPU while keeping draft on CPU or mock.

This is the first useful server experiment because normal cloud GPU machines usually expose dGPU but not iGPU.

Recommended baselines:

```text
A. dGPU-only autoregressive decoding
B. CPU draft + dGPU verify, fixed k
C. CPU draft + dGPU verify, adaptive k
D. oracle fixed k selected offline from logs
```

Metrics:

```text
TTFT
TPOT
tokens/s
acceptance rate
mean selected k
rejection rate
GPU utilization
energy/token if available
```

Interpretation:

```text
If CPU draft + dGPU verify beats dGPU-only autoregressive, the speculative algorithm has value.
If adaptive beats fixed-k, the scheduler has value.
If CPU draft is too slow, that motivates iGPU offload.
```

## Stage 2: dGPU Draft + dGPU Verify

Goal: compare against conventional same-device speculative decoding.

Recommended baselines:

```text
dGPU target only
dGPU draft + dGPU verify fixed-k
dGPU draft + dGPU verify adaptive-k
CPU draft + dGPU verify adaptive-k
```

Interpretation:

```text
If dGPU draft helps but consumes verifier resources, iGPU offload may improve resource isolation.
If dGPU draft is much faster than CPU draft, the draft backend matters more than the scheduler alone.
```

## Stage 3: Real iGPU Draft + dGPU Verify

Goal: validate the heterogeneous claim.

The current Intel server profile is a good target for this stage:

```text
CPU   => Intel(R) Core(TM) Ultra 7 356H
GPU.0 => Intel(R) Graphics [0xb0a0] (iGPU)
GPU.1 => Intel(R) Arc(TM) Pro B60 Graphics (dGPU)
NPU   => Intel(R) AI Boost
```

Probe the OpenVINO mapping before running model experiments:

```bash
python -m pip install -e '.[intel]'
python scripts/probe_openvino_devices.py
```

Expected first mapping:

```text
draft_device: GPU.0
verify_device: GPU.1
```

Required machine properties:

```text
Linux bare metal or device passthrough
/dev/dri/renderD* visible for iGPU
Intel GPU.0 and GPU.1 visible through OpenVINO, or another iGPU+dGPU pair available
OpenVINO, ONNX Runtime DirectML, or another iGPU backend available
intel_gpu_top or vendor equivalent available for GPU utilization
```

Recommended baselines:

```text
dGPU-only autoregressive
CPU draft + dGPU verify adaptive-k
dGPU draft + dGPU verify adaptive-k
iGPU draft + dGPU verify fixed-k
iGPU draft + dGPU verify adaptive-k
```

The paper claim is strongest if:

```text
iGPU adaptive improves latency or energy over CPU draft.
iGPU adaptive avoids dGPU contention compared with dGPU draft.
adaptive-k approaches oracle-k and outperforms fixed-k.
output distribution is unchanged under exact speculative verification.
```

## Does Code Need to Change Later?

The runtime should not need to change if new backends implement the same two interfaces:

```python
class DraftEngine:
    def propose(self, context: list[int], depth: int) -> DraftBatch:
        ...

class VerifyEngine:
    def verify(self, context: list[int], drafted: list[int]) -> VerifyResult:
        ...
```

Expected future changes:

```text
Add CpuDraftBackend
Add IgpuDraftBackend
Add DgpuVerifyBackend
Add dGPU-only autoregressive baseline
Add real power/utilization profilers
```

Expected stable files:

```text
src/heterospec/runtime.py
src/heterospec/scheduler.py
src/heterospec/types.py
src/heterospec/reporting.py
```

## Minimal Real Backend Rule

Do not move KV cache between devices in the first real implementation.

Pass only:

```text
iGPU/CPU draft -> dGPU verify: token IDs
dGPU verify -> scheduler: accepted length, correction token, optional bonus token
```

This keeps cross-device communication small and makes the heterogeneous experiment easier to reason about.

# [RK3588S][RKNPU 0.9.8] Intermittent single-output INT8 corruption and multi-core `failed to submit` on identical inputs

DAYU210 (OpenHarmony), RK3588S, RKNPU driver 0.9.8, `librknnrt.so` 2.3.2 (`429f97ae6b@2025-04-09T09:09:27`).

## Minimal reproduction

- Probe: [`src/rk_repeat.c`](https://github.com/yi-gua-ji/dayu210-edgein-npu/blob/master/src/rk_repeat.c) — one W8A8 `L00_mlp_up` subgraph, fixed INT8 input, sequential `rknn_run`, no OpenMP / Transformer / session / quant-dequant. Iteration 0 is the byte-comparison baseline, not a golden reference.
- Model: `L00_mlp_up_w8a8.rknn` (25,332,331 B, SHA-256 `5cb0c9a835ee890a4afe6a18c579b3c1f084c5cd0f4485765786dc604e6cbf39`, MD5 `8eec990056d7a41ea205e0b381763e0c`), attached to this issue as `artifacts/rk_repeat_L00_mlp_up_w8a8.rknn`. It is a single W8A8 M=1 projection (2048→6144×2) exported from layer 0 of the BF16 EdgeIn-Omni-2B Thinker by [`src/e5_decode_export.py`](https://github.com/yi-gua-ji/dayu210-edgein-npu/blob/master/src/e5_decode_export.py); binary models are excluded from the repository by `.gitignore`, so please use the issue attachment.

Build and run (1000 iterations per case, core masks `0=CORE_0, 1=CORE_1, 2=CORE_2, 3=CORE_0_1, 4=CORE_0_1_2, 5=AUTO`; IO `0=zero-copy`, `1=zero-copy + rknn_mem_sync`, `2=rknn_inputs_set / rknn_outputs_get`):

~~~sh
aarch64-linux-gnu-gcc -O2 src/rk_repeat.c -I"$RKNN_INC" -L"$RKNN_LIB" -lrknnrt -o rk_repeat_e71
./lib/ld-linux-aarch64.so.1 --library-path ./lib ./rk_repeat_e71 \
    ./L00_mlp_up_w8a8.rknn 1000 0 3
~~~

The probe reports both `max_signed_i8_diff` (interpreting output bytes as INT8) and `max_byte_diff` (raw unsigned byte difference). Earlier runs reported only unsigned byte differences; those are explicitly corrected below.

## Findings (signed INT8 error, differing iterations per 1000)

### M=1 graph, three physical cores × three IO modes

| IO | CORE_0 | CORE_1 | CORE_2 |
|---|---:|---:|---:|
| 0 zero-copy | **1** (it=215, off=3902, signed=119, byte=137) | 0 | 0 |
| 1 zero-copy + sync | 0 | 0 | 0 |
| 2 standard inputs_set / outputs_get | 0 | 0 | 0 |

An earlier run showed 1/1000 on CORE_1 (signed=119, byte=137) and 2/1000 on CORE_2 with IO 1/2; the fault is low-probability and not bound to a fixed core or IO mode.

### M=256 graph, zero-copy, single core

| core | bad/1000 | first_bad | offset | max signed INT8 | max byte diff |
|---|---:|---:|---:|---:|---:|
| CORE_0 | 1 | 173 | 821089 | 1 | 1 |
| CORE_1 | 3 | 103 | 819582 | **180** | 171 |
| CORE_2 | 1 | 74 | 444062 | 1 | 1 |

Both 1-LSB and large single-element corruptions occur.

### Multi-core `CORE_0_1` (M=1, zero-copy, 1000 iterations)

10/1000 iterations differed by exactly **1 byte out of 6144**, with signed INT8 errors of 48–119 at recurring offsets (3902, 1590, 4918, 4902, 1574, 2870). An earlier `CORE_0_1` run additionally hit `failed to submit!` (`Conv:Y0#2`, ret=-1) after three single-byte differences; `CORE_0_1_2` and `AUTO` failed at iteration 0 (`Reshape:X_rs`, ret=-1). Subsequent independent single-core processes initially failed too (`failed to submit!`) and then recovered, suggesting residual driver/device state across processes.

## Questions

1. Is byte-identical output expected for a fixed core mask and identical INT8 input?
2. Are one-element signed INT8 errors of ~119–180 consistent with any known RKNPU 0.9.8 / runtime 2.3.2 issue on OpenHarmony?
3. Does the probe require additional cache synchronization or stride handling beyond the three IO modes tested?
4. Which ARM64 runtime/driver combination or diagnostic traces do you recommend to isolate both the single-element corruption and the multi-core `failed to submit` symptom?

## Notes

- Signed error magnitudes are now measured directly; earlier "Δ=254" figures were unsigned byte differences and should not be read as near-full-scale signed errors.
- Independent clean-boot reproduction for each core mask and cross-validation with another user-space `librknnrt.so` version are still pending.

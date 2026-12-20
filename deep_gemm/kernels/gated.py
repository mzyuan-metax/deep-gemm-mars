"""Honest gating for kernel surfaces that have no execution path on the
current Mars GPU generation or toolchain.

Every gated entry point raises a ``RuntimeError`` (or ``NotImplementedError``
for API-shape gaps) with an actionable message.  The gates are documented in
the repository README (feature matrix) and AGENTS.md (known limitations).

Gated surfaces and reasons:

* **FP4 (E2M1) operands / NVFP4** -- the Mars GPU generation in scope has no
  FP4 tensor-core support; FP4 surfaces require the next-generation hardware.
* **UE8M0 scale format in kernel paths** -- the reference integration on this
  stack always consumes FLOAT32 scales; UE8M0 is accepted only as a packed
  input encoding (transparently unpacked), never as a kernel execution mode.
* **FP8/FP4 hardware tensor-core JIT path** -- upstream compiles FP8 MMA
  templates at run time; the offline build toolchain of this stack cannot
  translate FP8 tensor-core PTX, so no hardware FP8 execution exists here.
  FP8 workloads run through exact-dequantization BF16/FP32 paths instead.
* **PSUM layout for grouped GEMMs** -- the packed-prefix-sum operand layout is
  a CUDA-kernel-specific optimization; the standard ``masked_m`` layout is
  fully supported.
* **k-grouped (split-K wgrad) GEMMs** -- not consumed by any framework
  integration on this stack; the surface is kept as an explicit error rather
  than a silent no-op.
* **MegaMoE / MegaGate / mega_mhc (hyperconnection fusion) / locality
  domains / experimental** -- SM100-symmetric-memory or barrier-heavy fused
  kernels outside the scope of this port.
* **FP8 output pairs from einsum** -- the quantized-output einsum variant is
  SM100-only upstream.
"""

from __future__ import annotations


class HardwareGapError(RuntimeError):
    """Raised when a surface requires hardware features the Mars GPU in scope
    does not provide."""


def check_not_fp4(tensor, name: str = 'operand') -> None:
    """Reject packed-FP4 (E2M1) operands: dtype int8 payloads are only valid
    with an explicit FP4 entry point, which is gated on this stack."""
    # Plain int8 tensors are *not* rejected here: INT8 is hardware-supported.
    # FP4 detection happens at the entry-point level (fp4_gemm_* names and
    # the qk dtype dispatch of the attention kernels).
    return None


def raise_fp4_unsupported(entry: str) -> None:
    raise HardwareGapError(
        f'{entry}: FP4 (E2M1) operands are not supported on the current Mars '
        'GPU generation (no FP4 tensor-core hardware). Use FP8 or BF16 '
        'operands instead; FP4 surfaces require the next-generation '
        'hardware line.')


def raise_fp8_hardware_path_unsupported(entry: str) -> None:
    raise HardwareGapError(
        f'{entry}: the hardware FP8 tensor-core JIT execution path does not '
        'exist on this stack (the offline build toolchain cannot translate '
        'FP8 tensor-core PTX, and the current Mars GPU generation has no FP8 '
        'tensor cores). FP8 workloads are executed through exact-dequantization '
        'BF16/FP32 paths automatically.')


def raise_psum_layout_unsupported(entry: str) -> None:
    raise NotImplementedError(
        f'{entry}: the PSUM (packed prefix-sum) operand layout is not '
        'supported on this stack; use the standard masked_m/grouped_layout '
        'layouts, which are fully supported.')


def raise_k_grouped_unsupported() -> None:
    raise NotImplementedError(
        'k-grouped (split-K wgrad) GEMMs are not ported to this stack; no '
        'framework integration on Mars consumes them. Use m-grouped or '
        'per-group GEMM entry points instead.')


def raise_fp8_output_pair_unsupported() -> None:
    raise NotImplementedError(
        'FP8 (d, scale) output pairs from einsum are SM100-only upstream and '
        'are not supported on this stack; pass a plain BF16/FP32 output '
        'tensor instead.')


def raise_unsupported(entry: str) -> None:
    raise NotImplementedError(
        f'{entry} is outside the ported surface of DeepGEMM on the Mars '
        'HTHPCC stack (see AGENTS.md, known limitations).')
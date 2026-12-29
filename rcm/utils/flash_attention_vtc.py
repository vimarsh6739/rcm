# SPDX-License-Identifier: Apache-2.0
"""One-direction attention JVPs using the dense and MagiMask forward paths."""

import triton
import vtc


def make_jvp(forward, *, q_only=False):
    """Reuse an upstream attention autotuner's candidates on its primal.

    A None tQ specializes out the explicit tangent instructions. Keep
    separate tuners for self-attention and constant-prompt cross-attention.
    """
    differentiated = vtc.fwddiff(forward.fn, fast_math=True)
    kernel = triton.autotune(configs=forward.configs, key=forward.keys)(differentiated)

    def launch(grid, q, k, v, dq, dk, dv, scale, lse, out, dout, *layout, **meta):
        return kernel[grid](
            vtc.Duplicated(q, dq),
            vtc.Const(k) if q_only else vtc.Duplicated(k, dk),
            vtc.Const(v) if q_only else vtc.Duplicated(v, dv),
            None, None, None, scale, vtc.Const(lse), vtc.Duplicated(out, dout), None,
            *[vtc.Const(arg) if hasattr(arg, "data_ptr") else arg for arg in layout],
            **meta,
        )

    return launch

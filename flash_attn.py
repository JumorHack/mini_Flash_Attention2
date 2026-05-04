"""
Flash Attention 2 框架（前向，CUDA 版）。

这一层只做三件事：
  1. 第一次 import 时用 torch.utils.cpp_extension.load 把 csrc/ 下的 .cpp / .cu
     JIT 编译成 PyTorch 扩展（编译产物缓存到 ~/.cache/torch_extensions）
  2. 暴露 autograd.Function 包装，签名与 reference_attention 对齐
  3. 处理一些 launcher 杂事（默认 sm_scale、shape/dtype 校验）

真正要写的 CUDA kernel 在：
  csrc/flash_attn_fwd.cu :: flash_attn_fwd_kernel
改完 .cu 后直接重跑 bench.py 即可，PyTorch 会按文件 mtime 自动重编。
"""
import os
import pathlib
import sys
import torch
from torch.utils.cpp_extension import load


_THIS_DIR = pathlib.Path(__file__).parent.resolve()
_CSRC_DIR = _THIS_DIR / "csrc"


def _build_extension():
    """JIT 编译 CUDA 扩展。第一次会比较慢，之后走缓存。"""
    sources = [
        str(_CSRC_DIR / "flash_attn.cpp"),
        str(_CSRC_DIR / "flash_attn_fwd.cu"),
    ]
    is_windows = sys.platform == "win32"
    # MSVC 默认按系统代码页（中文 Windows 下是 GBK）解析源文件，
    # 而我们的 .cpp/.cu 是 UTF-8（注释 + 报错信息里有中文），
    # 不加 /utf-8 会报 C2001 "常量中有换行符"。
    extra_cflags = ["/O2", "/utf-8"] if is_windows else ["-O3"]
    extra_cuda_cflags = [
        "-O3",
        "--use_fast_math",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    ]
    if is_windows:
        # 把 /utf-8 透传给 nvcc 调起的 host 编译器（MSVC）
        extra_cuda_cflags += ["-Xcompiler", "/utf-8"]
    return load(
        name="mini_flash_attn2",
        sources=sources,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        verbose=os.environ.get("FA2_VERBOSE", "0") == "1",
    )


# 模块级延迟加载：import 这个文件本身不会触发编译，第一次调用 flash_attention 才会
_ext = None


def _ext_module():
    global _ext
    if _ext is None:
        _ext = _build_extension()
    return _ext


# --------------------------------------------------------------------------- #
# Python 侧 launcher：这部分已经写好，正常情况下不用改
# --------------------------------------------------------------------------- #
class FlashAttention2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal=False, sm_scale=None):
        # 输入: (B, H, N, D)
        assert q.is_cuda and k.is_cuda and v.is_cuda, "FA2 需要 CUDA 张量"
        assert q.shape == k.shape == v.shape, "Q/K/V 形状必须一致（MVP 不支持 GQA/MQA）"
        B, H, N, D = q.shape
        assert D in {16, 32, 64, 128, 256}, f"HEAD_DIM={D} 暂不支持，请在 {16,32,64,128,256} 内"
        assert q.dtype in (torch.float16, torch.bfloat16), \
            f"CUDA kernel 只接 fp16 / bf16，收到 {q.dtype}"

        if sm_scale is None:
            sm_scale = 1.0 / (D ** 0.5)

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        o = _ext_module().flash_attn_fwd(q, k, v, causal, float(sm_scale))

        ctx.sm_scale = sm_scale
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        raise NotImplementedError(
            "backward 未实现：MVP 阶段只对比前向。需要的话再加一个 flash_attn_bwd_kernel。"
        )


def flash_attention(q, k, v, causal=False, sm_scale=None):
    """对外入口，签名与 reference_attention 对齐。"""
    return FlashAttention2.apply(q, k, v, causal, sm_scale)

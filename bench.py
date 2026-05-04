"""正确性 + 速度对比脚本。

用法:
  python bench.py                              # 默认 fp16, B=2 H=8 N=1024 D=64
  python bench.py --seqlen 4096 --causal
  python bench.py --dtype bf16 --dim 128
  python bench.py --skip-bench                 # 只校验正确性
"""
import argparse
import torch

from flash_attn import flash_attention
from reference import reference_attention


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def check_correctness(B, H, N, D, causal, dtype):
    torch.manual_seed(0)
    q = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
    k = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
    v = torch.randn(B, H, N, D, device="cuda", dtype=dtype)

    # reference 用 fp32 算更稳，再 cast 回来对比
    ref = reference_attention(q.float(), k.float(), v.float(), causal=causal).to(dtype)
    out = flash_attention(q, k, v, causal=causal)

    atol, rtol = (5e-2, 5e-2) if dtype == torch.float16 else (1e-2, 1e-2)
    diff = (ref - out).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    ok = torch.allclose(ref, out, atol=atol, rtol=rtol)

    print(f"[正确性] B={B} H={H} N={N} D={D} causal={causal} dtype={dtype}")
    print(f"          max|diff| = {max_diff:.6f}")
    print(f"          mean|diff|= {mean_diff:.6f}")
    print(f"          allclose  = {ok}")
    return ok


def _benchmark_fn(fn, q, k, v, causal, warmup=10, iters=50):
    for _ in range(warmup):
        fn(q, k, v, causal=causal)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(q, k, v, causal=causal)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms / iter


def speed_compare(B, H, N, D, causal, dtype):
    q = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
    k = torch.randn(B, H, N, D, device="cuda", dtype=dtype)
    v = torch.randn(B, H, N, D, device="cuda", dtype=dtype)

    t_ref = _benchmark_fn(reference_attention, q, k, v, causal)
    t_fa  = _benchmark_fn(flash_attention,    q, k, v, causal)

    # 也跑一下 PyTorch 内置 SDPA 作为参考上限（通常已经是 FA 实现）
    def _sdpa(qq, kk, vv, causal):
        return torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, is_causal=causal)
    t_sdpa = _benchmark_fn(_sdpa, q, k, v, causal)

    print(f"[速度]   B={B} H={H} N={N} D={D} causal={causal} dtype={dtype}")
    print(f"          reference (naive)  = {t_ref:.3f} ms / iter")
    print(f"          flash_attn (yours) = {t_fa:.3f} ms / iter   speedup vs naive = {t_ref / t_fa:.2f}x")
    print(f"          torch SDPA         = {t_sdpa:.3f} ms / iter   (内置参考上限)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch",  type=int, default=2)
    parser.add_argument("--heads",  type=int, default=8)
    parser.add_argument("--seqlen", type=int, default=1024)
    parser.add_argument("--dim",    type=int, default=64)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--dtype",  choices=list(DTYPES), default="fp16")
    parser.add_argument("--skip-bench", action="store_true", help="只跑正确性，不跑速度对比")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "需要 CUDA GPU（Triton 不支持 CPU/MPS）"
    dtype = DTYPES[args.dtype]

    ok = check_correctness(args.batch, args.heads, args.seqlen, args.dim, args.causal, dtype)
    print()
    if args.skip_bench:
        return
    if not ok:
        print(">>> 正确性未通过，跳过速度对比。先把 kernel 写对再来跑 benchmark。")
        return
    speed_compare(args.batch, args.heads, args.seqlen, args.dim, args.causal, dtype)


if __name__ == "__main__":
    main()

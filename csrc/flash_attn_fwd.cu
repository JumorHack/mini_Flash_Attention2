// Flash Attention 2 前向 —— CUDA kernel。
//
// 这个文件里：
//   - launch_flash_attn_fwd  ← Host 侧 launcher，已经写好（按 dtype/HEAD_DIM 分发）
//   - flash_attn_fwd_kernel  ← **你要填的 kernel**，下面有详细 TODO
//
// 设计约定（和 flash_attn.py 对齐）：
//   - 输入形状 (B, H, N, D)，contiguous，dtype 在 {fp16, bf16}
//   - 一个 block 处理 (batch, head) 内的 BLOCK_M 行 Q
//   - gridDim  = (cdiv(N, BLOCK_M), B * H)
//   - blockDim = (BLOCK_M)，每个 thread 负责一行 Q（最简单的 1D 映射）

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// --------------------------------------------------------------------------- //
// 编译期常量
// --------------------------------------------------------------------------- //
constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;

// dtype -> fp32 的统一转换，方便 kernel 里写
template <typename T> __device__ __forceinline__ float to_float(T x);
template <> __device__ __forceinline__ float to_float<__half>(__half x)         { return __half2float(x); }
template <> __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T> __device__ __forceinline__ T from_float(float x);
template <> __device__ __forceinline__ __half from_float<__half>(float x)             { return __float2half(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x){ return __float2bfloat16(x); }


// --------------------------------------------------------------------------- //
// Kernel：这里是你要实现的部分
// --------------------------------------------------------------------------- //
//
// 模板参数：
//   T         —— 输入 dtype（__half / __nv_bfloat16）
//   HEAD_DIM  —— D，编译期常量，便于循环展开和定 SRAM 大小
//
// 形状速查（行主序，stride 已 contiguous，可直接用 (b*H + h)*N*D + n*D + d 寻址）：
//   Q, K, V, O : (B, H, N, D)
//   L          : (B, H, N)，float
//
// 一个 thread block 的职责：
//   - 处理 (b, h) 这一对 attention head 中，从 m_start = blockIdx.x * BLOCK_M 开始的 BLOCK_M 行 Q
//   - 在内部循环遍历所有 KV tile，做 online softmax + 累积输出
//
template <typename T, int HEAD_DIM>
__global__ void flash_attn_fwd_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
          T* __restrict__ O,
        float* __restrict__ L,
    int B, int H, int N,
    float sm_scale,
    bool is_causal)
{
    // =========================================================================
    // TODO: 在这里实现 Flash Attention 2 前向 kernel
    // -------------------------------------------------------------------------
    // 上下文：
    //   - blockIdx.x = m_block_idx，blockIdx.y = b * H + h
    //   - blockDim.x = BLOCK_M，threadIdx.x 对应当前 block 内的行 i
    //   - 一行 Q / 一行 O 由一个 thread 全权负责，HEAD_DIM 维度在 thread 内部循环
    //
    // 推荐 SRAM 布局（用 __shared__）：
    //   Q_smem  : T   [BLOCK_M][HEAD_DIM]   一次性载入，整个 block 期间不变
    //   K_smem  : T   [BLOCK_N][HEAD_DIM]   每个 KV tile 重新载入
    //   V_smem  : T   [BLOCK_N][HEAD_DIM]
    //   S_smem  : float [BLOCK_M][BLOCK_N]  存当前 tile 的 logits（可选，也可寄存器）
    //
    // 算法骨架（FA2 forward，online softmax）：
    //   1. 算出 (b, h, m_start)；准备好 Q/K/V/O/L 的基址指针
    //   2. 协作把 Q_i (BLOCK_M, HEAD_DIM) 载入 Q_smem
    //   3. 每行维护:
    //        m_i = -INFINITY                     当前已见最大值（fp32 寄存器）
    //        l_i = 0.0f                          当前归一化分母    （fp32 寄存器）
    //        acc[HEAD_DIM] = {0.0f}              当前累积输出      （fp32 寄存器数组）
    //   4. for n_start in 0 .. N step BLOCK_N:
    //        a. 协作载入 K_j, V_j 到 SRAM；__syncthreads()
    //        b. (causal 优化) 若 n_start >= m_start + BLOCK_M，整块跳过
    //        c. S_ij[j] = sum_d Q_i[d] * K_j[d] * sm_scale       j ∈ [0, BLOCK_N)
    //        d. (causal) 把 j 对应的 global col > i 对应的 global row 的位置设为 -INF
    //        e. m_new = max(m_i, max_j S_ij[j])
    //        f. P_ij[j] = exp(S_ij[j] - m_new)
    //        g. alpha   = exp(m_i - m_new)
    //        h. l_i     = alpha * l_i + sum_j P_ij[j]
    //        i. acc[d]  = alpha * acc[d] + sum_j P_ij[j] * V_j[j][d]
    //        j. m_i     = m_new
    //        k. __syncthreads()  在下一次重写 K/V smem 前
    //   5. acc[d] /= l_i
    //   6. 写回 O_i[d]    （cast fp32 -> T）
    //   7. 写回 L_i = m_i + log(l_i)   （float，反向用）
    //
    // 提示 / 易错点：
    //   - SRAM 载入要 thread 协作。例如 BLOCK_M=BLOCK_N=64, HEAD_DIM=64：
    //     Q_smem 共 64*64=4096 个元素，64 个线程每人载入 64 个；K/V 同理。
    //   - 每个 KV tile 开始前 / 写完 K_smem 之后都要 __syncthreads()，
    //     否则会读到旧 tile 或半写状态。
    //   - 累积器 acc、m_i、l_i 全程 fp32；最后写 O 时再 cast 回 T，避免 fp16 累积误差。
    //   - HEAD_DIM 是模板常量，循环上 #pragma unroll 可以让 nvcc 全展开到寄存器。
    //   - causal mask 的全局列号 = n_start + j，全局行号 = m_start + i。
    //   - 边界：N 不一定是 BLOCK_M / BLOCK_N 的整数倍，越界行 / 列要 mask 成 -INF（K 侧）
    //     或不写出（Q 侧），否则会读越界内存。
    // =========================================================================
}


// --------------------------------------------------------------------------- //
// Host launcher：按 dtype 和 HEAD_DIM 分发到具体的 kernel 实例
// 这部分已经写好，正常情况下不用改
// --------------------------------------------------------------------------- //

template <typename T>
static void dispatch_head_dim(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    torch::Tensor& o, torch::Tensor& L,
    int B, int H, int N, int D,
    float sm_scale, bool is_causal,
    cudaStream_t stream)
{
    const dim3 grid(  (N + BLOCK_M - 1) / BLOCK_M, B * H );
    const dim3 block( BLOCK_M );

    auto qp = reinterpret_cast<const T*>(q.data_ptr());
    auto kp = reinterpret_cast<const T*>(k.data_ptr());
    auto vp = reinterpret_cast<const T*>(v.data_ptr());
    auto op = reinterpret_cast<      T*>(o.data_ptr());
    auto Lp = L.data_ptr<float>();

    #define LAUNCH(HD) \
        flash_attn_fwd_kernel<T, HD><<<grid, block, 0, stream>>>( \
            qp, kp, vp, op, Lp, B, H, N, sm_scale, is_causal);

    switch (D) {
        case  16: LAUNCH( 16); break;
        case  32: LAUNCH( 32); break;
        case  64: LAUNCH( 64); break;
        case 128: LAUNCH(128); break;
        case 256: LAUNCH(256); break;
        default: TORCH_CHECK(false, "unsupported HEAD_DIM=", D);
    }
    #undef LAUNCH

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_flash_attn_fwd(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    torch::Tensor& o, torch::Tensor& L,
    float sm_scale, bool is_causal)
{
    const int B = q.size(0);
    const int H = q.size(1);
    const int N = q.size(2);
    const int D = q.size(3);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (q.scalar_type() == torch::kHalf) {
        dispatch_head_dim<__half>(q, k, v, o, L, B, H, N, D,
                                  sm_scale, is_causal, stream);
    } else if (q.scalar_type() == torch::kBFloat16) {
        dispatch_head_dim<__nv_bfloat16>(q, k, v, o, L, B, H, N, D,
                                         sm_scale, is_causal, stream);
    } else {
        TORCH_CHECK(false,
            "FA2 CUDA kernel 只支持 fp16 / bf16，收到 ", q.scalar_type());
    }
}

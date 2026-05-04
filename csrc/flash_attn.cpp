// Flash Attention 2 前向 —— C++ / pybind 入口。
// 这部分已经写好，正常情况下不用改。
// 真正要填的算法在 flash_attn_fwd.cu 里的 flash_attn_fwd_kernel。

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

// 由 flash_attn_fwd.cu 提供
void launch_flash_attn_fwd(
    const torch::Tensor& q,   // (B, H, N, D)
    const torch::Tensor& k,   // (B, H, N, D)
    const torch::Tensor& v,   // (B, H, N, D)
    torch::Tensor& o,         // (B, H, N, D)
    torch::Tensor& L,         // (B, H, N), float32
    float sm_scale,
    bool is_causal);

static void check_inputs(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(),       name, " must be a CUDA tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dim() == 4,      name, " must be 4D (B, H, N, D)");
}

torch::Tensor flash_attn_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    bool is_causal,
    double sm_scale)
{
    check_inputs(q, "q");
    check_inputs(k, "k");
    check_inputs(v, "v");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "Q/K/V shape mismatch (MVP 不支持 GQA/MQA)");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "Q/K/V dtype mismatch");

    const auto B = q.size(0);
    const auto H = q.size(1);
    const auto N = q.size(2);
    const auto D = q.size(3);
    TORCH_CHECK(D == 16 || D == 32 || D == 64 || D == 128 || D == 256,
                "HEAD_DIM=", D, " 暂不支持，请在 {16,32,64,128,256} 内");

    const c10::cuda::CUDAGuard guard(q.device());

    auto o = torch::empty_like(q);
    auto L = torch::empty({B, H, N},
                          q.options().dtype(torch::kFloat32));

    launch_flash_attn_fwd(q, k, v, o, L,
                          static_cast<float>(sm_scale), is_causal);
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_attn_fwd", &flash_attn_fwd,
          "Flash Attention 2 forward (CUDA)",
          pybind11::arg("q"),
          pybind11::arg("k"),
          pybind11::arg("v"),
          pybind11::arg("is_causal") = false,
          pybind11::arg("sm_scale"));
}

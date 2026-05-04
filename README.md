# mini_Flash_Attention2

自己动手用 **CUDA** 实现 Flash Attention 2 前向 kernel 的最小框架。

## 文件

- [reference.py](reference.py) —— 朴素 PyTorch attention，作为正确性基准
- [csrc/flash_attn.cpp](csrc/flash_attn.cpp) —— C++ / pybind 入口（已写好）
- [csrc/flash_attn_fwd.cu](csrc/flash_attn_fwd.cu) —— **你要填的地方**：`flash_attn_fwd_kernel` 函数体留空，host launcher 已写好
- [flash_attn.py](flash_attn.py) —— Python 侧 launcher，第一次调用时 JIT 编译 `csrc/`（已写好）
- [bench.py](bench.py) —— 正确性校验 + 速度对比（含 naive、你的 FA2、torch SDPA 三方对比）

## 环境

需要 CUDA GPU + 装好 CUDA toolkit（`nvcc` 在 PATH 里）+ 与 PyTorch 匹配的编译器。

```bash
pip install -r requirements.txt
```

第一次跑 `bench.py` 时 PyTorch 会调用 `torch.utils.cpp_extension.load` 把 `csrc/` 下
的 `.cpp` / `.cu` 编成扩展模块（产物缓存到 `~/.cache/torch_extensions/`），之后只在
源文件 mtime 变化时重编。如果想看编译细节：

```bash
FA2_VERBOSE=1 python bench.py
```

## 用法

```bash
# 默认 fp16, B=2 H=8 N=1024 D=64
python bench.py

# 长序列 + causal
python bench.py --seqlen 4096 --causal

# 改 dtype / head dim
python bench.py --dtype bf16 --dim 128

# 只校验正确性，不跑速度（kernel 还没写完时用）
python bench.py --skip-bench
```

> 注意：CUDA kernel 只接 `fp16` / `bf16`，`--dtype fp32` 会被 launcher 拦下。

## 任务

打开 [csrc/flash_attn_fwd.cu](csrc/flash_attn_fwd.cu)，在 `flash_attn_fwd_kernel`
里按注释的 7 步算法填实现。host 侧 launcher（grid / block / dtype 分发）都已经准备好，
专注写 device kernel 即可。

未实现时跑 `python bench.py`：正确性会失败（`o` 是未初始化内存），这是预期，
确认框架能编译通过、能调起 kernel 就行。

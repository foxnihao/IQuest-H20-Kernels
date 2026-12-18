# IQuest H20 Kernels

2026 年九坤大模型性能优化挑战赛初赛，我们队在 NVIDIA H20 上提交的五道题的 CUDA 实现。[初赛最终榜](https://competition.iquestlab.com/contests/preliminary-round/standings)第 2 名，账号 `foxnihao`，总分 6632.6395。

从文章过来的朋友可以先看 [C 题的 solution 入口](C_isa_indexer.cu#L12006)。这个文件有一万多行，直接从最后的分支往回读会快很多。

## 五道题的计分版本

点题号看官方题面，点文件名跳到对应的 `solution`。耗时取自各题的比赛提交记录，各题的测试用例不同。

| 题目 | 算子 | CUDA 源码 | GPU 总耗时 (ms) | 得分 |
|:---:|:---|:---|---:|---:|
| [A](https://competition.iquestlab.com/contests/preliminary-round/problems/q1-swiglu-backward-fused-v1) | Grouped GEMM + SwiGLU 反向融合：计算 dP 与 dU | [A_swiglu_backward.cu](A_swiglu_backward.cu#L378) | 16.16 | 1285.0343 |
| [B](https://competition.iquestlab.com/contests/preliminary-round/problems/sink-attention-fa3-v1) | Sink Attention：基于 FA3 融合 8 个 Sink Token | [B_sink_attention.cu](B_sink_attention.cu#L2621) | 12.97 | 1133.9413 |
| [C](https://competition.iquestlab.com/contests/preliminary-round/problems/isa-block-mean-indexer-v1) | ISA Block-Mean Indexer：稀疏选择的打分与 Top-K | [C_isa_indexer.cu](C_isa_indexer.cu#L12006) | 1.81 | 1714.0942 |
| [D](https://competition.iquestlab.com/contests/preliminary-round/problems/batch-invariant-gqa-example-v1) | Batch-invariant GQA | [D_batch_invariant_gqa.cu](D_batch_invariant_gqa.cu#L2878) | 13.25 | 1069.5181 |
| [E](https://competition.iquestlab.com/contests/preliminary-round/problems/fp8-moe-training-example-v1) | FP8 MoE 正反向加速 | [E_fp8_moe.cu](E_fp8_moe.cu#L15376) | 68.94 | 1430.0516 |

## C 题的 13 次提交

同样四个用例，第一次通过时合计 5.96 ms，最后一次 1.81 ms。第 3、11 次没通过正确性检查。图中每次只标了一项代表性改动，前后两次的时延差可能来自多处改动。

![C 题每次提交的代表性优化和四个用例的 GPU 总耗时](C-latency.png)

读最终版时可以先找这三个分支。

- 当 `t_c + t_q <= 2176` 时，直接用 `contiguous` 写出索引并返回。
- 解码时，`t_q == 8` 且形状匹配的两组用例会尝试走 `launch_decode_graph`。
- 预填充时，`batch == 1`、`t_q == 8192`、`t_c` 为 0 或 24576 的用例会尝试走 `launch_full_graph`。

## 编译与使用

每道题都导出同名的 `extern "C" void solution(...)`，需要分别编译。以下是在 Linux 上为 Hopper 编译 C 题共享库的示例，需要支持 `sm_90a` 和源码所用 CUDA API 的工具链。

```bash
sha256sum -c SHA256SUMS
mkdir -p build
nvcc -std=c++17 -O3 -arch=sm_90a -Xcompiler -fPIC -shared C_isa_indexer.cu -lcuda -o build/C.so
```

这里保留了比赛提交时的特定形状分支和静态工作区，只统一了源码换行符。调用前请核对对应题面的张量布局、精度和尺寸约束。仓库不含官方评测器或测试数据，编译共享库本身无法复现榜单时延。

## 许可

[MIT License](LICENSE)

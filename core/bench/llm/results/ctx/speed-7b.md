ggml_cuda_init: found 1 CUDA devices (Total VRAM: 7619 MiB):
  Device 0: Orin, compute capability 8.7, VMM: yes, VRAM: 7619 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |           pp512 |        440.22 ± 1.60 |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |           tg128 |         13.67 ± 0.01 |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |   pp512 @ d2048 |        417.45 ± 0.34 |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |   tg128 @ d2048 |         13.43 ± 0.01 |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |   pp512 @ d4096 |        397.26 ± 0.14 |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |   tg128 @ d4096 |         13.22 ± 0.01 |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |   pp512 @ d8192 |        364.71 ± 0.40 |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |   tg128 @ d8192 |         12.85 ± 0.01 |

build: unknown (0)

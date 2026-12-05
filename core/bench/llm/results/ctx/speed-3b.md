ggml_cuda_init: found 1 CUDA devices (Total VRAM: 7619 MiB):
  Device 0: Orin, compute capability 8.7, VMM: yes, VRAM: 7619 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |           pp512 |        946.78 ± 6.64 |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |           tg128 |         26.92 ± 0.02 |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |   pp512 @ d2048 |        883.42 ± 2.07 |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |   tg128 @ d2048 |         26.25 ± 0.05 |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |   pp512 @ d4096 |        823.33 ± 1.50 |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |   tg128 @ d4096 |         25.70 ± 0.03 |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |   pp512 @ d8192 |        732.85 ± 1.79 |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |   tg128 @ d8192 |         24.80 ± 0.02 |

build: unknown (0)

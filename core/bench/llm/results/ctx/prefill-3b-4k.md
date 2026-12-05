ggml_cuda_init: found 1 CUDA devices (Total VRAM: 7619 MiB):
  Device 0: Orin, compute capability 8.7, VMM: yes, VRAM: 7619 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |          pp4096 |        900.30 ± 0.01 |
| qwen2 3B Q4_K - Medium         |   1.95 GiB |     3.40 B | CUDA       |  99 |            tg32 |         26.97 ± 0.07 |

build: unknown (0)

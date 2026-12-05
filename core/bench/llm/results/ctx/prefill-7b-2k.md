ggml_cuda_init: found 1 CUDA devices (Total VRAM: 7619 MiB):
  Device 0: Orin, compute capability 8.7, VMM: yes, VRAM: 7619 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |          pp2048 |        433.53 ± 0.53 |
| qwen2 7B Q4_K - Medium         |   4.36 GiB |     7.62 B | CUDA       |  99 |            tg32 |         13.68 ± 0.01 |

build: unknown (0)

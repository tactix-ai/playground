# Jetson Orin Nano Super 8GB 编译 llama.cpp 复测

[对应掘金首发教程](https://juejin.cn/post/7716844684623282186)。北京时间 2026 年 12 月 19 日至 20 日，在一块已有 JetPack、开发工具和模型的 Jetson 上测试。每个标为“从空目录开始”的构建都重新解压并配置，没有复用构建树或 ccache。没有重装系统、清理系统页缓存、修改功耗模式或主动制造整机 OOM。

## 先看结果

| 记录 | 本次得到的结果 | 可核对的材料 |
| --- | --- | --- |
| 归档 | 直连中断，中转完整。两个地址续传均失败 | [网络记录](network.csv)、[独立下载](host-source.csv)、[文件比对](raw/net/trees.log)、[中转包比对](raw/net/mirror-tree.log) |
| 系统 CMake 3.22.1，4 路构建 | 双目标 1,692.93 秒，原目录增量 520.65 秒，另起空目录全量 2,180.75 秒 | [阶段统计](build.csv)、[双目标](raw/main-tools.json)、[增量](raw/main-all.json)、[全量](raw/full-build.json)、[配置缓存](raw/config/main.txt) |
| 两轮 6 路双目标构建 | CMake 4.2.1 耗时 1,251.22 秒，系统 3.22.1 耗时 1,289.19 秒。两轮均无 OOM | [首轮进程组](raw/six-cgroup.log)、[固定工具链](raw/pinned-cgroup.log)、[固定工具链内存采样](raw/pinned-memory.csv) |
| 双目标构建的 CUDA 推理 | 默认 CLI 有回答但没有卸载行。日志级别 4，3B 模型 37/37，显式 0 层时 0/37 | [原命令](raw/inference/published.meta)、[原输出](raw/inference/published.out)、[卸载行](raw/layers/complete.err)、[回答](raw/layers/complete.out)、[对照](raw/layers/zero.err) |
| 运行与编译时禁用 GPU | 隐藏 GPU 时设备列表为 (none)，CPU 版 tg32 为 13.04 ± 0.09 tok/s | [设备列表](raw/controls/hide-devices.log)、[启动警告](raw/layers/hidden.err)、[3B CPU 测速](raw/controls/cpu-bench.log) |
| 7B 首发命令 | pp512 为 438.93 ± 1.62 tok/s，tg128 为 13.00 ± 0.02 tok/s | [程序输出](raw/inference/original-bench.out)、[起止状态](raw/inference/original-bench.meta)、[缺第二片](raw/inference/missing-part.err) |
| 新旧构建、3 款模型 | 另起的 JSON 轮，3 次均值和样本标准差按每次耗时重算 | [bench.csv](bench.csv)、[执行前后 OC3](events.csv)、[二进制与模型摘要](raw/inference/evidence.log) |
| CUDA 架构分离测试 | 纯 sm_86 失败 209，纯 sm_87 成功。混合 sm_86 在禁用 JIT 和缓存后失败 223 | [冷缓存结果](cold.csv)、[内核](scripts/probe.cu)、[禁用 JIT 的实跑](raw/cold/native-cli.log) |

## 离线复核

使用 Python 3.10 或更高版本和 Bash，分析和核对只用标准库，无需 GPU。克隆仓库后进入 `core/bench/llm/build-20261219/`，或进入独立复现包的解压目录。请保留 Python 的断言检查。

```bash
python3 -B verify.py
python3 -B analyze.py
python3 -B verify.py
```

`verify.py` 核对清单（如有）、脚本语法、预期错误、配置、模型摘要记录、频率设置和退出码，并在临时目录重算 6 张 CSV，逐字节比对。`analyze.py` 在当前目录重写这 6 张表。先验证原文件，再验证重建结果。两次均应以 `Record checks and CSV replay passed.` 结束。另有从主机下载记录整理的 `host-source.csv`，不参与设备测速。画图使用 [plot.py](plot.py)，本次用 Matplotlib 3.9.4 和 Hiragino Sans GB。其他平台可把 `CJK_FONT` 设为本机简体中文字体文件路径后运行 `python3 -B plot.py`。

## 在 Jetson 上复跑

这次的 [环境](raw/main-env.log) 为 JetPack 6.2.1+b38、L4T 36.4.3、[Ubuntu 22.04.5](raw/config/record.log)、GCC 11.4、CUDA 12.6.68、Unix Makefiles。6 个 CPU 核在线，MAXN_SUPER，CPU0 和 GPU 的频率上下限分别为 1,728 MHz 和 1,020 MHz。总内存约 7,620 MiB，zram 约 3,810 MiB。保留桌面和系统服务，未记录室温。脚本针对该板的 sysfs 路径，换平台须确认传感器和频率节点对应关系。

若要跑全套推理，请核对 [3B](https://modelscope.cn/models/Qwen/Qwen2.5-3B-Instruct-GGUF)、[7B](https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct-GGUF/files) 和 [1.5B](https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF) 的 Q4_K_M 文件，模型放在 `~/models/`。此目录不含模型、上游源码归档和编译产物。新机器不需要先有旧版程序。只做双目标编译可跳过模型校验和推理。

这里的 `verify.py` 针对随附的这批记录，会校验当时的具体时间、速度和错误。复跑时只复制采集脚本，另行查看新输出，避免把不同设备的正常差异判成失败。

在复现材料所在目录打开 Bash。**用独立目录复跑**，避免覆盖随包记录。以下步骤都沿用这个终端。

```bash
home_dir="$PWD"
trial=$(mktemp -d "$HOME/llama-study.XXXXXXXX") &&
  cp -R scripts "$trial/" && cd "$trial" && mkdir raw
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin
cmake --version
dpkg-query -W -f='${binary:Package} ${Status} ${Version}\n' build-essential cmake curl libssl-dev git
(cd "$HOME/models" && sha256sum -c "$home_dir/model.sha256")
```

下载以下[固定提交](https://github.com/ggml-org/llama.cpp/tree/5f490d7bfe78844e6390c869454c149fd7e003a8)的归档。直连不可用时，可在另一台机器下载并复制到 `$trial/source.tar.gz`，或在 URL 前加 `https://gh-proxy.com/`。中转由第三方提供，保持摘要校验。

```bash
commit=5f490d7bfe78844e6390c869454c149fd7e003a8
sha=2465457fd509247f0a6de4345172063aeed9594d2e214937d6bad997bafce6a6
url="https://github.com/ggml-org/llama.cpp/archive/$commit.tar.gz"
curl -fsSL --connect-timeout 15 --max-time 1200 --retry 3 \
  --retry-max-time 1200 -o source.tar.gz "$url" &&
  echo "$sha  source.tar.gz" | sha256sum -c - &&
  gzip -t source.tar.gz
```

每步成功再继续。构建脚本还会读归档内的 Git 提交号。若换用旧标签包，压缩文件摘要不同，须使用下表中的对应值。只验证编译时，单独执行下方第一行即可。

`inference.sh` 需要 4 个模型文件。它会在独立目录放置第一片的软链接，验证缺少分片时的报错。若 `~/llama.cpp/build/bin/llama-bench` 已存在，还会运行该程序并把结果标为 `nov`，运行前请确认该文件可信且对应下表 11 月快照。没有旧程序时自动跳过该组。

```bash
bash scripts/build.sh source.tar.gz "$sha" main 4
bash scripts/inference.sh
grep '^exit=' raw/inference/*.meta
bash scripts/check-layers.sh
grep '^exit=' raw/layers/*.meta
cat raw/inference/devices.out
cat raw/inference/published.meta raw/inference/published.out
grep 'offloaded .* layers to GPU' raw/layers/{complete,zero}.err
cat raw/layers/complete.out raw/inference/original-bench.out
```

推理脚本为了收集失败情况，会继续跑后续项目。请检查各自的 `.meta`，预期只有 `missing-part` 返回非零。完整命令和当时的结果见 [首发 CLI](raw/inference/published.meta)、[64 个 token 上限的输出](raw/layers/complete.out)和 [37/37 层日志](raw/layers/complete.err)。生成文字有随机性，无须逐字相同。

### 分项对照

以下命令依次执行。各脚本分开记录，`matrix.sh` 和 `cold.sh` 故意触发失败，查看各日志末尾的 `exit=`。`cold.sh` 需要 `matrix.sh` 的产物。`extra.sh` 要先于 `dependencies.sh` 运行，前者会新建 `raw/controls/`。只做增量构建时可跳过 `full.sh`，它会解压新的 commit 包从头构建。

```bash
bash scripts/matrix.sh
bash scripts/no-ui.sh main
(cd main && python3 -B ../scripts/measure.py main-all cmake --build build -j4)
ctest --test-dir main/build -N
ctest --test-dir main/build -R '^test-quantize-fns$' --output-on-failure
bash scripts/extra.sh
bash scripts/dependencies.sh
bash scripts/cold.sh
bash scripts/full.sh source.tar.gz
```

- [默认架构](raw/matrix/default.log)只配置并编译一个 `acc.cu.o`，对照[机器码](raw/matrix/default-acc-elf.log)与 [PTX](raw/matrix/default-acc-ptx.log)。[native 配置失败](raw/matrix/native.log)，[Debug 反例](raw/matrix/configrelease.log)只编 ggml-base。[禁用预构建界面](raw/no-ui.log)只编资源目标，实际使用另解压的 commit 包。
- [第一次内核试验](kernels.csv)按常规、只设禁用 PTX JIT、只设强制 PTX JIT 的顺序运行，没关缓存，纯 PTX 在第二种条件也曾成功。[第二次试验](scripts/cold.sh)每次启动新进程，始终关闭缓存，禁用或强制时同时设置两种对应的 JIT 变量。以第二组判断。八项组合只用于小程序，未按该组合完整构建 llama.cpp。
- CPU 恢复试验使用 [extra.sh](scripts/extra.sh)，本次先跑 extra 再补查依赖。试验用 `timeout` 在约 15 秒后终止编译，随后从同一构建树以 `-j2` 继续。参见[中断](raw/controls/stop.log)、[续编](raw/cpu-continue.json)。[禁用下载的 APT 模拟](raw/controls/deps.log)返回 100，[普通模拟](raw/controls/apt-plan.log)准备升级 6 个包，[禁升级模拟](raw/controls/apt-kept.log)返回 0，实际安装状态以 [dpkg](raw/controls/dpkg.log) 为准。均未安装或更新包。
- 选做 `bash scripts/parallel.sh source.tar.gz "$sha"` 和 `bash scripts/pinned.sh source.tar.gz "$sha"`。要求 systemd 用户服务、cgroup v2 内存和交换空间控制器。脚本会核实上限，未生效时停止。前者采用用户服务的 PATH，本板选到 CMake 4.2.1。后者要求系统 CMake 3.22.1。原机两轮 `-j6` 复测均用标签包。运行 `bash scripts/collect.sh` 可对齐本次的缓存快照，预期已完成上述全部构建。原机调度脚本 [follow.sh](scripts/follow.sh) 已包含推理、架构试验、增量构建和第一轮 6 路编译，勿与手工步骤重复执行。
- 网络试验在单独的空目录复制 `scripts` 后，依次执行 `bash scripts/fetch.sh`、`bash scripts/network.sh`、`bash scripts/official.sh`。第二步需要第一步留下至少 1 MiB 的 `official.tar.gz`。这组会联网并尝试第三方中转。首轮短请求限时 160 秒。两项续传与中转下载并行，直连长请求与中转有重叠，均不能用作带宽比较。可用 `bash scripts/prepare.sh article.tar.gz` 与 `bash scripts/prepare.sh resume-official.tar.gz` 比较完整文件和残包。末条在本次应失败。
- [history.sh](scripts/history.sh)只用于已有两轮旧记录的原机。若手头有两份同提交归档，执行 `python3 -B scripts/source_check.py 官方包 文件二`。去掉首层目录，跳过目录项，比较路径集合、对象类型、权限、文件内容的 SHA-256 或链接目标，同时检查归档提交号。[11 月](raw/history/nov.log)和 [12 月](raw/history/dec.log)的历史时间来自原构建日志与文件修改时间。

## 归档身份与统计口径

| 归档 | 字节 | SHA-256 |
| --- | ---: | --- |
| b12233 完整提交包，主机从 GitHub 下载，Jetson 经中转下载 | 39,163,223 | `2465457fd509247f0a6de4345172063aeed9594d2e214937d6bad997bafce6a6` |
| b12233 留存标签包，4 路与两次 6 路双目标使用 | 39,154,253 | `76572f95d0ce2b7603fe77d472d29f7df9f0f9c12ae126d8b167252212e8babe` |
| [11 月快照对应的提交包](https://github.com/ggml-org/llama.cpp/tree/0e4e925e8fa3d784b39f450050511576a0c8869b) | 39,803,498 | `18946f42f017fb2ef999121abc39a793491054d9b4d240f26550d22cd6b1c7a5` |
| 11 月留存 master 包 | 39,798,018 | `c9871003a5ac18ffe08b57b53566c642527f8564d1227c342f905ec933248caa` |

各路构建只测一次。[定时器](scripts/measure.py)从创建子进程之前开始，以单调时钟计时，命令退出后停止，最大时长 7,200 秒。约每秒采一次整机可用内存、Swap、内核 `oom_kill` 计数、tj 温度及 CPU0、GPU 频率。若可用内存低于 450 MiB 且空闲交换空间低于 800 MiB，或 tj 达到 90 °C，脚本会终止自身创建的构建进程组。报告 `MemTotal − MemAvailable` 的采样最大值作为整机内存占用估计，含其他负载，无法据此还原编译器 RSS 或采样间隙的瞬时峰值。双目标 `-j4` 的整机占用估计峰值为 3,790.20 MiB，最低可用 3,829.54 MiB，Swap 最高 586.50 MiB。固定系统 CMake 的 6 路试验另做了 2,352 次进程组采样，从配置前到编译结束，间隔约半秒。`memory.current` 采样最高 3,716.5 MiB，含文件缓存，`memory.swap.current` 最高约 7.50 MiB。计时 JSON 的 `ready` 仅表示轮询时看到了可执行权限，不能用作链接完成时间。

主构建期间也在下载和核验源码。架构配置、详细日志和 UI 资源检查有部分重叠，只验证功能。各大构建、测速均串行。7B 的默认表格和 JSON 是独立两轮，OC3 差值来自前后读数。首轮校验尝试的 [first-archive-check.log](raw/first-archive-check.log) 未进入编译，不计入耗时。

本地保留原始文件。原机有 247 个原始记录文件和 21 个试验脚本，取回后已对两个目录分别核对文件名和内容的 SHA-256 清单。分享包用 `USER`、示例目录和地址占位符替换了用户名、临时目录标识和部分内存地址，去掉了终端颜色、加载进度控制字符、行尾空白及多余的文件末尾空行。21 个试验脚本与实跑文件逐字节相同。原机配置快照的校验值针对脱敏之前的文件。分享包使用自己的 `MANIFEST.sha256`，保留零字节标准错误文件。

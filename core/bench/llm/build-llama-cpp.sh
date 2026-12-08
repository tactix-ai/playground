#!/bin/bash
# 在 Jetson Orin (JetPack 6.2, CUDA 12.6) 上编译 llama.cpp CUDA 版
# 踩过的坑都写在注释里，别删
set -e
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CUDACXX=/usr/local/cuda/bin/nvcc

cd ~

# ① 源码：GitHub 在国内基本不可用（clone 会报 GnuTLS recv error -110）
#    用 tarball + 支持 Range 的镜像，脚本会自动校验 gzip 完整性
#    实测用的快照：2026-11-26 master，39,798,018 字节，
#    sha256 c9871003a5ac18ffe08b57b53566c642527f8564d1227c342f905ec933248caa
#    要固定版本：把 heads/master 换成 tags/<release>，并核对 sha256。
REF="${REF:-heads/master}"   # 固定版本：REF=tags/bXXXX
URL="https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/archive/refs/${REF}.tar.gz"
TAR=llama.cpp.tar.gz

rm -f "$TAR"
for i in $(seq 1 60); do
  if [ -s "$TAR" ] && gzip -t "$TAR" 2>/dev/null; then break; fi
  curl -L -C - -s --retry 5 --retry-delay 3 -o "$TAR" "$URL" || true
  echo "  第 $i 轮，$(stat -c %s "$TAR" 2>/dev/null || echo 0) 字节"
  sleep 3
done
gzip -t "$TAR" || { echo "下载不完整，退出"; exit 1; }

rm -rf llama.cpp
mkdir llama.cpp
tar xzf "$TAR" -C llama.cpp --strip-components=1
cd llama.cpp

# ② CMAKE_BUILD_TYPE 必须在 configure 阶段给。
#    `cmake --build --config Release` 在 Linux Makefile 生成器下是无效的，
#    会导致编出一个没优化的版本，速度差好几倍。
# ③ Orin 是 sm_87。不指定时 CMake 按默认列表编 50/61/70/75/80/86/89/90 八个架构，
#    没有 87 的原生 kernel（sm_86 的 cubin 能在 Orin 上跑，但白等几倍编译时间）。
# ④ LLAMA_CURL 已废弃（现在管 HTTPS/TLS 的是 LLAMA_OPENSSL，默认 ON），
#    旧教程里的 -DLLAMA_CURL=OFF 传了也只是警告，不再需要。
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc

# ⑤ -j6 会 OOM（8GB 统一内存 + CUDA 编译单元很重），老老实实 -j4。
#    实测耗时约 45 分钟。
cmake --build build -j4

# ⑥ 自检：没链接上 CUDA 就是白编
ls -l build/bin/llama-bench
ldd build/bin/llama-bench | grep -i cuda || echo "!! 没链接 CUDA，检查 GGML_CUDA"
./build/bin/llama-cli --list-devices
echo "编译完成"

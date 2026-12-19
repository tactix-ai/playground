#!/bin/bash
set -eu
export LC_ALL=C
commit=5f490d7bfe78844e6390c869454c149fd7e003a8
mkdir -p raw/net
function download_archive(){
 local name=$1 url=$2 file=$1.tar.gz rc=0
 echo "$name $url"; date -Is
 curl -sSfL --connect-timeout 15 --max-time 160 -o "$file" -w 'http=%{http_code} bytes=%{size_download} seconds=%{time_total} redirects=%{num_redirects}\n' "$url" || rc=$?
 echo "curl_exit=$rc"
 if [ -s "$file" ]; then
  sha256sum "$file"
  if gzip -t "$file"; then echo gzip_ok; gzip -dc "$file" | git get-tar-commit-id || true; tar tzf "$file" | head -1; else echo gzip_failed; fi
 fi
 date -Is
}
base=https://github.com/ggml-org/llama.cpp/archive/$commit.tar.gz
download_archive official "$base" >raw/net/official.log 2>&1
download_archive proxy "https://gh-proxy.com/$base" >raw/net/proxy.log 2>&1
download_archive codeload "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$commit" >raw/net/codeload.log 2>&1

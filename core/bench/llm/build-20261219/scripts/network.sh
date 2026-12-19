#!/bin/bash
# Run from workspace root after fetch.sh has produced official.tar.gz (partial is OK).
set -eu
export LC_ALL=C GIT_TERMINAL_PROMPT=0
commit=5f490d7bfe78844e6390c869454c149fd7e003a8
base=https://github.com/ggml-org/llama.cpp/archive/$commit.tar.gz
mkdir -p raw/net
function get_source(){
  local name=$1 url=$2 mode=$3 file rc=0
  file="$name.tar.gz"
  test ! -e "$file"
  echo "$name $url"; date -Is
  if [ "$mode" = resume ]; then
    head -c 1048576 official.tar.gz >"$file"
    echo "start_size=$(stat -c %s "$file")"
    curl -sfSL -C - --connect-timeout 15 --max-time 600 -o "$file" -w 'http=%{http_code} bytes=%{size_download} seconds=%{time_total}\n' "$url" || rc=$?
  else
    curl -sfSL --retry 3 --connect-timeout 15 --max-time 1200 -o "$file" -w 'http=%{http_code} bytes=%{size_download} seconds=%{time_total}\n' "$url" || rc=$?
  fi
  echo "curl_exit=$rc"
  if [ -s "$file" ]; then
    stat -c %s "$file"
    sha256sum "$file"
    if gzip -t "$file"; then gzip -dc "$file" | git get-tar-commit-id; else echo gzip_failed; fi
  fi
  date -Is
}
function clone_tag(){
 date -Is
 rc=0
 timeout 480 git -c credential.helper= clone --depth 1 --branch b12233 --single-branch https://github.com/ggml-org/llama.cpp.git from-git || rc=$?
 echo "clone_exit=$rc"
 if [ "$rc" = 0 ]; then git -C from-git rev-parse HEAD; fi
 date -Is
}
get_source resume-official "$base" resume >raw/net/resume-official.log 2>&1 &
get_source resume-proxy "https://gh-proxy.com/$base" resume >raw/net/resume-proxy.log 2>&1 &
get_source article "https://gh-proxy.com/$base" full >raw/net/article.log 2>&1 &
wait
clone_tag >raw/net/clone.log 2>&1

#!/bin/bash
set -eu
export LC_ALL=C
commit=5f490d7bfe78844e6390c869454c149fd7e003a8
url="https://github.com/ggml-org/llama.cpp/archive/$commit.tar.gz"
test ! -e direct.tar.gz
date -Is
echo "$url"
rc=0
curl -fsSL --retry 3 --retry-max-time 1200 --connect-timeout 15 --max-time 1200 -w 'http=%{http_code} bytes=%{size_download} seconds=%{time_total}\n' -o direct.tar.gz "$url" || rc=$?
echo "curl_exit=$rc"
date -Is
if [ "$rc" = 0 ]; then
 echo "2465457fd509247f0a6de4345172063aeed9594d2e214937d6bad997bafce6a6  direct.tar.gz" | sha256sum -c -
 gzip -t direct.tar.gz
 gzip -dc direct.tar.gz | git get-tar-commit-id
fi

#!/bin/bash
# 下载 onnxruntime 运行库到 lib/,头文件到 include/
# 优先官方发布包;若 glibc 不兼容(老 CentOS)或下载失败,
# 自动改从 PyPI wheel(manylinux2014,兼容 CentOS7)提取运行库
set -e
cd "$(dirname "$0")"
mkdir -p include lib tmp_ort

PY=""
for c in python3 python; do
  command -v $c >/dev/null 2>&1 && PY=$c && break
done

# 下载某版本的头文件(github 直连失败时走 jsdelivr CDN,国内可用)
hdrs() {
  local V=$1
  local b1="https://cdn.jsdelivr.net/gh/microsoft/onnxruntime@v$V/include/onnxruntime/core/session"
  local b2="https://raw.githubusercontent.com/microsoft/onnxruntime/v$V/include/onnxruntime/core/session"
  for f in onnxruntime_c_api.h onnxruntime_c.h onnxruntime_float16.h onnxruntime_run_options_config_key.h; do
    curl -fsSL --connect-timeout 15 -o "include/$f" "$b1/$f" 2>/dev/null \
      || curl -fsSL --connect-timeout 15 -o "include/$f" "$b2/$f" 2>/dev/null \
      || echo "   (跳过 $f,该版本可能没有此文件)"
  done
  [ -f include/onnxruntime_c_api.h ]
}

try_official() {
  local V=$1
  echo "== 尝试官方发布包 onnxruntime $V =="
  curl -fsSL --connect-timeout 20 -o tmp_ort/ort.tgz \
    "https://github.com/microsoft/onnxruntime/releases/download/v$V/onnxruntime-linux-x64-$V.tgz" || return 1
  tar xzf tmp_ort/ort.tgz -C tmp_ort || return 1
  local so
  so=$(find tmp_ort -name 'libonnxruntime.so*' | head -1)
  [ -n "$so" ] || return 1
  if ldd "$so" 2>&1 | grep -q 'not found'; then
    echo "   官方包 $V 与系统 glibc 不兼容,换用 PyPI wheel ..."
    return 1
  fi
  find tmp_ort -name 'libonnxruntime.so*' -exec cp {} lib/ \;
  find tmp_ort -path '*include/onnxruntime*' -name '*.h' -exec cp {} include/ \; || true
  hdrs "$V" || true
  return 0
}

try_wheel() {
  local V=$1
  echo "== 尝试 PyPI wheel onnxruntime $V(manylinux,兼容老 glibc)=="
  [ -n "$PY" ] || { echo "   没有 python3,无法解析 PyPI 下载地址"; return 1; }
  local url
  url=$($PY - "$V" <<'PYEOF'
import json, sys, urllib.request
ver = sys.argv[1]
try:
    with urllib.request.urlopen("https://pypi.org/pypi/onnxruntime/%s/json" % ver, timeout=30) as r:
        data = json.load(r)
except Exception:
    sys.exit(1)
for f in data.get("urls", []):
    n = f.get("filename", "")
    if n.endswith(".whl") and "x86_64" in n and any(
            t in n for t in ("manylinux2014", "manylinux1", "manylinux_2_17")):
        print(f["url"]); sys.exit(0)
sys.exit(1)
PYEOF
) || return 1
  [ -n "$url" ] || { echo "   $V 没有 manylinux2014/manylinux1 版 wheel"; return 1; }
  curl -fsSL --connect-timeout 20 -o tmp_ort/ort.whl "$url" || return 1
  unzip -oq tmp_ort/ort.whl -d tmp_ort/pkg || return 1
  echo "   wheel 里的动态库:"
  find tmp_ort/pkg -name '*.so*' -print | head
  # 拷贝主库(排除 providers 等扩展)
  find tmp_ort/pkg -name 'libonnxruntime*.so*' ! -name '*providers*' -exec cp {} lib/ \;
  cd lib
  # wheel(zip)里存不了软链,文件通常带版本号;无论何种命名,保证产出 libonnxruntime.so
  target=""
  for f in libonnxruntime.so libonnxruntime.so.*; do
    [ -e "$f" ] || continue
    target="$f"
    break
  done
  if [ -z "$target" ]; then
    echo "!! wheel 里没找到 libonnxruntime 动态库,完整文件清单:"
    find "../tmp_ort/pkg" -type f | head -20
    cd ..
    return 1
  fi
  [ -e libonnxruntime.so ] || ln -s "$target" libonnxruntime.so
  echo "   链接库: $target -> libonnxruntime.so"
  cd ..
  ls -l lib/
  [ -e lib/libonnxruntime.so ] || return 1
  hdrs "$V"
}

for V in 1.15.1 1.14.1 1.13.1 1.12.1; do
  if try_official "$V"; then echo "== onnxruntime $V 就绪 =="; exit 0; fi
done
for V in 1.14.1 1.13.1 1.12.1; do
  if try_wheel "$V"; then echo "== onnxruntime $V(wheel)就绪 =="; exit 0; fi
done

echo "!! onnxruntime 下载失败。手动方案:"
echo "   1. 任一可联网机器从 https://github.com/microsoft/onnxruntime/releases 下载"
echo "      onnxruntime-linux-x64-1.12.1.tgz,解压把 lib/*.so 拷到本目录 lib/,"
echo "      include/onnxruntime/core/session/*.h 拷到 include/"
echo "   2. 或 pip download onnxruntime==1.12.1 取出 libonnxruntime.so"
exit 1

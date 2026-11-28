#!/bin/bash
# 下载 onnxruntime 运行库到 lib/,头文件到 include/
# 主来源:NuGet 官方包 microsoft.ml.onnxruntime(内含 linux-x64 的 libonnxruntime.so 与全部 C 头文件)
# 备选:GitHub 官方发布包
# 注意:预编译库要求 glibc >= 2.28(Rocky/Alma 8+/Ubuntu 20.04+/Debian 11+ 等;CentOS 7 请使用 Docker)
set -e
cd "$(dirname "$0")"
mkdir -p include lib tmp_ort
rm -rf tmp_ort/pkg tmp_ort/ort.nupkg tmp_ort/ort.tgz

# NuGet 包里只有 onnxruntime_c_api.h(无 c.h 包装,代码也只用前者)
hdrs_ok() { [ -f include/onnxruntime_c_api.h ]; }

# 按 ELF 里的 SONAME 补别名,保证运行时一定能按 DT_NEEDED 找到库
fix_soname() {
  command -v readelf >/dev/null 2>&1 || return 0
  local soname
  soname=$(readelf -d lib/libonnxruntime.so 2>/dev/null | awk '/SONAME/{print $NF}' | tr -d '[]')
  if [ -n "$soname" ] && [ "$soname" != "libonnxruntime.so" ]; then
    ln -sf libonnxruntime.so "lib/$soname"
    echo "   SONAME: $soname -> libonnxruntime.so(已建别名)"
  fi
}

try_nuget() {
  local V=$1
  echo "== 尝试 NuGet 官方包 Microsoft.ML.OnnxRuntime $V =="
  curl -fsSL --connect-timeout 30 -o tmp_ort/ort.nupkg \
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$V/microsoft.ml.onnxruntime.$V.nupkg" || return 1
  unzip -oq tmp_ort/ort.nupkg -d tmp_ort/pkg || return 1
  find tmp_ort/pkg -path '*linux-x64*' -name 'libonnxruntime*.so*' ! -name '*providers*' -exec cp {} lib/ \;
  find tmp_ort/pkg -path '*native/include*' -name '*.h' -exec cp {} include/ \;
  [ -e lib/libonnxruntime.so ] || { echo "   包里没有 linux-x64 的 libonnxruntime.so"; return 1; }
  hdrs_ok || { echo "   包里缺少 C 头文件"; return 1; }
  if ldd lib/libonnxruntime.so 2>&1 | grep -q 'not found'; then
    echo "   该版本与系统 glibc 不兼容:"
    ldd lib/libonnxruntime.so 2>&1 | grep 'not found' | head -3
    return 1
  fi
  fix_soname
  echo "   运行库与头文件就绪"
  return 0
}

try_github() {
  local V=$1
  echo "== 尝试 GitHub 官方发布包 $V =="
  curl -fsSL --connect-timeout 20 -o tmp_ort/ort.tgz \
    "https://github.com/microsoft/onnxruntime/releases/download/v$V/onnxruntime-linux-x64-$V.tgz" || return 1
  tar xzf tmp_ort/ort.tgz -C tmp_ort || return 1
  find tmp_ort -name 'libonnxruntime.so*' ! -name '*providers*' -exec cp {} lib/ \;
  find tmp_ort -path '*include*' -name '*.h' -exec cp {} include/ \; || true
  [ -e lib/libonnxruntime.so ] || return 1
  ldd lib/libonnxruntime.so 2>&1 | grep -q 'not found' && return 1
  fix_soname
  return 0
}

for V in 1.17.1 1.16.3 1.15.1; do
  if try_nuget "$V"; then echo "== onnxruntime $V(nuget)就绪 =="; exit 0; fi
done
for V in 1.17.1 1.15.1; do
  if try_github "$V"; then echo "== onnxruntime $V(github)就绪 =="; exit 0; fi
done

echo "!! onnxruntime 下载失败。手动方案:"
echo "   从 nuget.org 下载 Microsoft.ML.OnnxRuntime(nupkg 即 zip),"
echo "   把 runtimes/linux-x64/native/*.so 拷到 lib/,build/native/include/*.h 拷到 include/"
exit 1

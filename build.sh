#!/bin/bash
# ============================================================
# OCR 服务(PaddleOCR + onnxruntime)一键安装依赖 + 编译
# 适用: CentOS 7/8/Stream、Rocky Linux、AlmaLinux
# 用法: bash build.sh
# ============================================================
set -e
cd "$(dirname "$0")"

if command -v dnf >/dev/null 2>&1; then PKG="dnf"; else PKG="yum"; fi

PKGS="gcc gcc-c++ make libcurl-devel unzip python3 pkgconfig opencv-devel"

MAJOR=$(sed -n 's/.* release \([0-9]*\)\..*/\1/p' /etc/redhat-release 2>/dev/null || echo 0)
echo "== 系统版本: $(cat /etc/redhat-release 2>/dev/null || echo 未知) =="$'\n'

# CentOS/Rocky/Alma 8 的 devel 包在 PowerTools 源,9 在 CRB 源
if [ "$MAJOR" = "8" ]; then
  $PKG install -y epel-release || true
  $PKG config-manager --set-enabled powertools 2>/dev/null || \
  $PKG config-manager --set-enabled PowerTools 2>/dev/null || true
elif [ "$MAJOR" = "9" ]; then
  $PKG install -y epel-release || true
  $PKG config-manager --set-enabled crb 2>/dev/null || true
fi

echo "== 安装系统依赖 =="
if ! $PKG install -y $PKGS; then
  echo ""
  echo "!! 官方源安装失败(常见原因: CentOS 7 已停止维护,源失效)"
  echo "!! 尝试切换到 vault 归档源 ..."
  sed -i -e 's|^mirrorlist=|#mirrorlist=|g' \
         -e 's|^#baseurl=http://mirror.centos.org|baseurl=http://vault.centos.org|g' \
         /etc/yum.repos.d/CentOS-*.repo 2>/dev/null || true
  sed -i -e 's|^metalink=|#metalink=|g' \
         -e 's|^#baseurl=http://download.fedoraproject.org/pub/epel|baseurl=https://archives.fedoraproject.org/pub/archive/epel|g' \
         /etc/yum.repos.d/epel*.repo 2>/dev/null || true
  $PKG clean all
  $PKG install -y $PKGS
fi

echo ""
echo "== 下载 onnxruntime 运行库 =="
bash ort_fetch.sh

echo ""
echo "== 下载 PaddleOCR 模型 =="
bash models_fetch.sh

echo ""
echo "== 编译 =="
OCV=""
for n in opencv4 opencv3 opencv; do
  if pkg-config --exists $n; then OCV=$n; break; fi
done
[ -n "$OCV" ] || { echo "!! pkg-config 找不到 OpenCV(opencv-devel 未装好?)"; exit 1; }
echo "OpenCV: $(pkg-config --modversion $OCV)"

# 显式只链实际使用的三个 OpenCV 模块(避免 pkg-config 全量列表引入 contrib 依赖;
# core/imgproc/imgcodecs 在 opencv-core 运行库中均有)
g++ -std=c++11 -O2 -Wall -pthread -o ocr-server main.cpp paddle_ocr.cpp gif_decode.cpp \
    $(pkg-config --cflags $OCV) -Iinclude \
    -Wl,--as-needed \
    -lopencv_core -lopencv_imgproc -lopencv_imgcodecs \
    -Llib -lonnxruntime -lcurl \
    -Wl,-rpath,'$ORIGIN/lib'

echo ""
echo "== 自检(加载模型)=="
./ocr-server --selftest

echo ""
echo "=============================================="
echo " 编译与自检完成!"
echo " 启动:   ./ocr-server 8080"
echo " 测试:   curl 'http://127.0.0.1:8080/ping'"
echo " 识别:   curl -X POST http://127.0.0.1:8080/ocr \\"
echo "          -H 'Content-Type: application/json' \\"
echo "          -d '{\"url\":\"https://某图片地址/a.jpg\"}'"
echo "=============================================="

#!/bin/bash
# 从 rapidocr-onnxruntime 的 PyPI 包提取 PaddleOCR v4 onnx 模型 + 字典到 models/
# (PyPI 国内可直连,比 github 稳;模型仅几 MB)
set -e
cd "$(dirname "$0")"
mkdir -p models tmp_models

PY=""
for c in python3 python; do
  command -v $c >/dev/null 2>&1 && PY=$c && break
done
[ -n "$PY" ] || { echo "!! 需要 python3 解析 PyPI 下载地址:yum install -y python3"; exit 1; }

get_url() {
  $PY - "$1" <<'PYEOF'
import json, sys, urllib.request
ver = sys.argv[1]
try:
    with urllib.request.urlopen(
            "https://pypi.org/pypi/rapidocr-onnxruntime/%s/json" % ver, timeout=30) as r:
        data = json.load(r)
except Exception:
    sys.exit(1)
for f in data.get("urls", []):
    if f.get("filename", "").endswith(".whl"):
        print(f["url"]); sys.exit(0)
sys.exit(1)
PYEOF
}

for V in 1.3.25 1.3.24 1.3.23 1.3.22 1.3.21 1.3.20 1.3.19 1.3.18 1.3.17 1.3.16; do
  echo "== 尝试 rapidocr-onnxruntime $V =="
  URL=$(get_url "$V" || true)
  [ -n "$URL" ] || continue
  curl -fsSL --connect-timeout 20 -o tmp_models/ocr.whl "$URL" || continue
  rm -rf tmp_models/pkg
  mkdir -p tmp_models/pkg
  unzip -oq tmp_models/ocr.whl -d tmp_models/pkg || continue
  cnt=$(find tmp_models/pkg -name '*.onnx' | wc -l)
  [ "$cnt" -ge 2 ] || continue
  find tmp_models/pkg -name '*.onnx' -exec cp {} models/ \;
  # 字典 txt 只从模型目录拷(新版 RapidOCR 把字典内嵌进 onnx,可能没有 txt)
  find tmp_models/pkg -path '*models*' -name '*.txt' -exec cp {} models/ \; 2>/dev/null || true
  rm -rf tmp_models
  echo "== 模型就绪(models/):"
  ls models
  exit 0
done

echo "!! 模型下载失败。手动方案:任一机器 pip download rapidocr-onnxruntime==1.3.24,"
echo "   解压 whl,把 models/ 里的 det/cls/rec onnx 和 ppocr_keys_v1.txt 拷到本目录 models/"
exit 1

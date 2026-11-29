#!/bin/bash
# 从 rapidocr-onnxruntime 的 PyPI 包提取 PaddleOCR v4 onnx 模型 + 字典到 models/
# (PyPI 国内可直连,比 github 稳;模型仅几 MB)
set -e
cd "$(dirname "$0")"
mkdir -p models tmp_models

# ============ server 版大模型(精度更高,单张慢 10 倍以上)============
# 用法: bash models_fetch.sh server   → 下到 models/server/,再 ./ocr-server --model=server
if [ "$1" = "server" ] || [ "$1" = "--server" ]; then
  MS="https://modelscope.cn/models/RapidAI/RapidOCR/resolve/master/onnx/PP-OCRv4"
  HF="https://huggingface.co/RapidAI/RapidOCR/resolve/main/onnx/PP-OCRv4"
  mkdir -p models/server
  get_big() {  # $1=相对路径 $2=落地文件名 $3=最小字节数
    for B in "$MS" "$HF"; do
      echo "   下载 $B/$1"
      if curl -fL --connect-timeout 20 --max-time 1800 -o "models/server/$2" "$B/$1"; then
        SZ=$(wc -c < "models/server/$2")
        if [ "$SZ" -ge "$3" ]; then echo "   OK $2 ($((SZ/1024/1024)) MB)"; return 0; fi
        echo "   文件过小($SZ 字节),换下一个源"
      fi
    done
    rm -f "models/server/$2"
    return 1
  }
  echo "== 下载 PP-OCRv4 server 版检测模型(约 113MB)"
  get_big "det/ch_PP-OCRv4_det_server.onnx" "ch_PP-OCRv4_det_server.onnx" 100000000 || {
    echo "!! det server 模型下载失败,可手动从 ModelScope 下: $MS/det/"; exit 1; }
  echo "== 下载 PP-OCRv4 server 版识别模型(约 90MB)"
  get_big "rec/ch_PP-OCRv4_rec_server.onnx" "ch_PP-OCRv4_rec_server.onnx" 80000000 || {
    echo "!! rec server 模型下载失败,可手动从 ModelScope 下: $MS/rec/"; exit 1; }

  # 字典与方向分类模型和 mobile 版通用,直接复用 models/ 里的
  if ls models/*keys*.txt >/dev/null 2>&1; then
    cp models/*keys*.txt models/server/ && echo "== 字典已复用 models/ 下的"
  else
    echo "== 补齐识别字典 ppocr_keys_v1.txt"
    for u in \
      "https://gitee.com/paddlepaddle/PaddleOCR/raw/main/ppocr/utils/dict/ppocr_keys_v1.txt" \
      "https://cdn.jsdelivr.net/gh/PaddlePaddle/PaddleOCR@main/ppocr/utils/dict/ppocr_keys_v1.txt"; do
      curl -fsSL --connect-timeout 20 -o models/server/ppocr_keys_v1.txt "$u" || continue
      [ "$(wc -l < models/server/ppocr_keys_v1.txt)" -gt 1000 ] && break
    done
  fi
  for f in models/*cls*.onnx; do [ -f "$f" ] && cp "$f" models/server/ && break; done

  echo "== server 模型就绪(models/server/):"
  ls -lh models/server
  echo
  echo "启动方式:"
  echo "  ./ocr-server --model=server --threads=\$(nproc)     # 精度优先,单张 2~15 秒"
  exit 0
fi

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
  # 字典 txt 只从模型目录拷(注意不能写 *models*,会误匹配 tmp_models 这个临时目录名)
  find tmp_models/pkg -path '*/models/*.txt' -exec cp {} models/ \; 2>/dev/null || true
  rm -rf tmp_models

  # 新版 RapidOCR 的 wheel 不附带字典;多源补齐:
  # 1) paddleocr 官方 PyPI 包(内含 ppocr_keys_v1.txt,PyPI 通道最稳)
  # 2) gitee / jsdelivr / github raw
  if ! ls models/*keys*.txt >/dev/null 2>&1; then
    echo "== 补齐识别字典 ppocr_keys_v1.txt =="
    mkdir -p tmp_models
    DURL=$(curl -fsSL --connect-timeout 20 "https://pypi.org/pypi/paddleocr/2.7.0.3/json" | grep -oE '"url":"https://files\.pythonhosted\.org[^"]*\.whl"' | head -1 | cut -d'"' -f4 || true)
    if [ -n "$DURL" ]; then
      echo "   paddleocr 官方包: $DURL"
      if curl -fsSL --connect-timeout 30 -o tmp_models/paddleocr.whl "$DURL"; then
        unzip -oq tmp_models/paddleocr.whl -d tmp_models/po || true
        DICTF=$(find tmp_models/po -name 'ppocr_keys_v1.txt' | head -1)
        if [ -n "$DICTF" ]; then
          cp "$DICTF" models/ppocr_keys_v1.txt
          echo "   字典来自 paddleocr 官方包"
        fi
      fi
    fi
    for u in \
      "https://gitee.com/paddlepaddle/PaddleOCR/raw/main/ppocr/utils/dict/ppocr_keys_v1.txt" \
      "https://cdn.jsdelivr.net/gh/PaddlePaddle/PaddleOCR@main/ppocr/utils/dict/ppocr_keys_v1.txt" \
      "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/dict/ppocr_keys_v1.txt"; do
      ls models/*keys*.txt >/dev/null 2>&1 && break
      echo "   $u"
      curl -fsSL --connect-timeout 20 -o models/ppocr_keys_v1.txt "$u" || continue
      L=$(wc -l < models/ppocr_keys_v1.txt)
      if [ "$L" -gt 1000 ]; then echo "   字典就绪($L 行)"; break; fi
      echo "   内容异常($L 行),换下一个源"
    done
    rm -rf tmp_models
    ls models/*keys*.txt >/dev/null 2>&1 || echo "   (未拿到字典,服务端将枚举模型内嵌字典)"
  fi
  echo "== 模型就绪(models/):"
  ls models
  exit 0
done

echo "!! 模型下载失败。手动方案:任一机器 pip download rapidocr-onnxruntime==1.3.24,"
echo "   解压 whl,把 models/ 里的 det/cls/rec onnx 和 ppocr_keys_v1.txt 拷到本目录 models/"
exit 1

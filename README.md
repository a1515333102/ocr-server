# ocr-server — 图片文字识别 HTTP 服务(PaddleOCR / C++ / CentOS / 宝塔)

[![build](https://github.com/a1515333102/ocr-server/actions/workflows/build.yml/badge.svg)](https://github.com/a1515333102/ocr-server/actions/workflows/build.yml)

收到请求 → 解析 JSON 里的 `url` → 服务器下载该图片 → **PaddleOCR(PP-OCRv4)**识别文字 → **直接返回文字本身**(没识别到内容返回空)。

引擎:DBNet 文本检测 + 方向分类 + CRNN 识别,经 onnxruntime 推理,与 RapidOCR 同款模型转换,中文准确率远高于 Tesseract。纯 C++ 服务,无 Python 运行时依赖。

## 最快上手

**Docker(推荐):**

```bash
docker run -d --name ocr-server -p 8080:8080 --restart unless-stopped \
  ghcr.io/a1515333102/ocr-server:latest
```

或 `docker compose up -d`(配置见 `docker-compose.yml`)。

**国内拉取加速**:GHCR 直连较慢,可改用南京大学镜像站(已验证可用):

```bash
docker pull ghcr.nju.edu.cn/a1515333102/ocr-server:latest
docker run -d --name ocr-server -p 8080:8080 --restart unless-stopped \
  ghcr.nju.edu.cn/a1515333102/ocr-server:latest
```

**更新到最新版**(容器无状态,先删再建即可;走加速源):

```bash
docker pull ghcr.nju.edu.cn/a1515333102/ocr-server:latest && \
docker rm -f ocr-server && \
docker run -d --name ocr-server -p 8080:8080 --restart unless-stopped \
  ghcr.nju.edu.cn/a1515333102/ocr-server:latest --port=8080
```

之后每次我这边 push 新版本,服务器执行上面这一条命令就完成更新。

**免 Docker:** 到 [Releases](https://github.com/a1515333102/ocr-server/releases) 下载 `ocr-server-linux-x64.tar.gz`,解压到任意目录直接 `./ocr-server 8080`——内含二进制 + 运行库 + 模型,无需编译。产物在 Rocky Linux 9 容器里构建,**要求系统 glibc ≥ 2.28**(Rocky/Alma 8+、Ubuntu 20.04+、Debian 11+ 等);CentOS 7 裸机不支持,请改用上面的 Docker 方式(镜像自带系统,任何宿主机都能跑)。

> CI:每次 push 到 main 自动构建并发布 GHCR 镜像;打 `v*` tag 自动发 Release。若在仓库 Secrets 里配置 `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN`,会自动同步发布到 Docker Hub(Docker Hub 自带的 autobuild 功能已仅限付费账户,所以用 Actions 推送)。

## 一、部署(宝塔服务器上)

```bash
# 1. 上传整个 ocr-server 目录到服务器,例如 /www/ocr-server
cd /www/ocr-server

# 2. 一键装依赖 + 下模型 + 编译 + 自检
bash build.sh

# 3. 前台试跑
./ocr-server 8080
```

build.sh 会自动:

- yum 安装 gcc / opencv-devel / libcurl / unzip / python3(自动处理 CentOS7 源失效、8/9 的 PowerTools/CRB 源)
- 下载 onnxruntime 运行库(优先官方包,老 glibc 自动改用 PyPI manylinux 版提取)
- 从 PyPI 提取 PP-OCRv4 的 det/cls/rec 模型 + 中文字典(共约 16MB)
- 编译并自检(`--selftest` 加载模型验证)

另开一个终端验证:

```bash
curl 'http://127.0.0.1:8080/ping'
# {"code":0,"msg":"pong"}

curl -X POST 'http://127.0.0.1:8080/ocr' \
     -H 'Content-Type: application/json' \
     -d '{"url":"https://某图片地址/test.jpg"}'
# HTTP 200,body 直接就是识别出的文字(多行文字带换行)
```

## 二、接口说明

### POST /ocr(推荐)

```json
{"url": "https://example.com/image.jpg"}
```

> 不带路径直接 `POST http://ip:8080/` 也可以,效果完全相同;`GET /` 仍是健康检查。

### GET /ocr

```
/ocr?url=https%3A%2F%2Fexample.com%2Fimage.jpg
```

### 返回(text/plain,UTF-8)

| 情况 | HTTP 状态码 | body |
|---|---|---|
| 识别到文字 | 200 | 一行文本(多个文本块按阅读顺序以空格分隔,不含换行) |
| 没识别到文字 | 200 | 空 |
| 请求不对(缺 url、JSON 格式错) | 400 | 错误原因 |
| 图片下载失败 / 解析失败 / 推理出错 | 500 | 错误原因 |

每次识别都会打印到服务日志(docker logs 可见),包含耗时、图片地址和完整识别文本。

图片大小上限 20MB;下载超时 30 秒;支持 jpg/png/bmp/webp/gif 等常见格式。

### Python 调用示例

```python
import requests
r = requests.post("http://127.0.0.1:8080/ocr", json={"url": "https://xxx/a.jpg"}, timeout=120)
r.raise_for_status()  # 出错时抛异常(HTTP 400/500)
print(r.text)         # 识别出的文字;没有文字时是空字符串
```

## 三、挂成常驻服务(二选一)

### 方式 A:宝塔"进程守护管理器"(Supervisor)

- 名称:`ocr-server`
- 启动命令:`/www/ocr-server/ocr-server --port=8080`
- 运行用户:root,进程数:1
- **目录要设为 /www/ocr-server**(程序从当前目录找 models/ 和 lib/,或用 `--det=` 显式指定路径)

### 方式 B:systemd(推荐,更稳)

`ocr-server.service` 里已配置好 `WorkingDirectory=/www/ocr-server`(按实际路径修改):

```bash
cp ocr-server.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now ocr-server
journalctl -u ocr-server -f     # 看实时日志
```

## 四、对外提供服务

**方式 1:直接开放端口** — 宝塔 → 安全 → 放行 8080,且云服务商安全组也放行(两层都要)。

**方式 2:nginx 反向代理(推荐)** — 宝塔 → 网站 → 设置 → 反向代理,目标 `http://127.0.0.1:8080`;或配置文件加:

```nginx
location /api/ocr {
    proxy_pass http://127.0.0.1:8080/ocr;
    proxy_read_timeout 120s;
}
```

用反代时建议:`./ocr-server --port=8080 --host=127.0.0.1`,不对外暴露端口。

## 五、启动参数

```
./ocr-server [端口] [--port=8080] [--host=0.0.0.0] [--det-side=960]
             [--det=模型] [--rec=模型] [--cls=模型] [--dict=字典] [--selftest]
```

- 模型路径默认从**当前目录的 models/** 自动扫描(文件名含 det/rec/cls/.txt 即可),换模型只要替换文件
- `--det-side`:检测前图片最长边,默认 1288(小字表格友好);追求更快可设 960/768
- `--selftest`:只加载模型验证环境,不启动服务

## 六、常见问题

**启动报"加载模型失败"或 libonnxruntime.so 找不到**
```bash
ls lib/ models/          # 应有 libonnxruntime.so* 和 3 个 onnx + 1 个 txt
./ocr-server --selftest  # 看具体报错
ldd lib/libonnxruntime.so | grep 'not found'   # 检查依赖
```

**onnxruntime 从哪来**:NuGet 官方包 `Microsoft.ML.OnnxRuntime`(微软发布渠道,内含 linux-x64 动态库与 C 头文件),要求系统 glibc ≥ 2.28;CentOS 7 裸机不满足,请用 Docker。

**PyPI / github 下载慢或失败**:脚本已内置多版本重试;仍失败时按脚本尾部的"手动方案"在别的机器下载后传上去。

**识别速度**:CPU 上单张普通截图约 0.5~2 秒(取决于图片大小和 `--det-side`)。识别是串行的,并发出图片时排队处理。

**内存占用**:常驻约 300MB(模型加载后),小内存服务器(1G)建议加 swap。

**想换更新/其他模型**:只要名字里带 det/rec/cls 的 PP-OCR 系列 onnx(RapidOCR 转换版都行),放 models/ 重启即可;rec 模型要配套对应字典 txt。

**准确率仍不满意的场景**:v4 mobile 模型对文档/截图/清晰横排文字很强;手写、艺术字、严重模糊的图可再换 server 版模型(更大更慢)或提需求升级方案。

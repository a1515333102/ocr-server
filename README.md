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
# HTTP 200,body 直接就是识别出的文字(多个文本块合并为一行)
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

图片大小上限 20MB;下载超时 30 秒;jpg/png/bmp 必有支持;**gif 由程序自带解码器兜底(只取第一帧)**,不依赖系统 OpenCV 是否编译了 GIF;webp/heic 取决于系统 OpenCV 是否编译了对应解码器(报错信息里会写清实际格式)。

### 排查用:拿每一行的框和置信度(debug)

同一个接口,body 里加 `"debug":1`,返回 JSON 而不是纯文本:

```bash
curl -X POST http://127.0.0.1:8080/ocr -H 'Content-Type: application/json' \
  -d '{"url":"https://.../a.jpg","debug":1}'
```

```json
{"code":0,"ms":812,"text":"道具兑换 确认 取消",
 "stats":"size=500x498 hash=8f2a1c0d3b4e5f60 boxes=4 kept=4 avg=0.95",
 "lines":[{"x":61,"y":120,"w":180,"h":24,"s":0.972,"t":"道具兑换"}]}
```

`lines` 每项是**原图坐标**下的框、置信度和该框文字。哪一行漏了/读错,一眼能看出是"根本没框到"还是"框到了但读错"。日志里的 `hash=` 是输入字节指纹,用来确认服务器拿到的图和本地复现的是不是同一份。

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
./ocr-server [端口] [--port=8080] [--host=0.0.0.0] [--det-side=1288]
             [--min-score=0.6] [--upscale=1.5] [--model=server] [--models=目录] [--threads=4]
             [--det=模型] [--rec=模型] [--cls=模型] [--dict=字典]
             [--selftest] [--ocr-file=图片]
```

- 模型路径默认从**当前目录的 models/** 自动扫描(文件名含 det/rec/cls/.txt 即可),换模型只要替换文件
- `--det-side`:检测前图片最长边,默认 1288(小字表格友好);追求更快可设 960/768,小字多可设 1600/1920
- `--min-score`:文本行置信度下限(0~1),低于它的行丢弃,默认 0 不过滤;花背景/表情包/噪声图建议 0.6
- `--upscale`:小图放大倍数,**默认 1.5**,只对最长边不到 960 的图生效(手机长截图等大图不动,速度不受影响)。字太小、白字压高光、名字条被描边切成几截的图靠它把行检全;对已清晰的小图可能多出个别杂字,`--upscale=1` 可关掉
- `--model=server`:改用 `models/server/` 下的 server 版大模型(见下节)
- `--models=目录`:自定义模型扫描目录;`--threads=N`:推理线程数,默认 4
- `--ocr-file=图片`:不起服务,直接识别本地一张图,打印文字后退出(排查/回归测试用)
- `--selftest`:只加载模型验证环境,不启动服务

### 换成 server 版模型(精度优先,慢很多)

```bash
bash models_fetch.sh server      # 下 det 109MB + rec 87MB 到 models/server/(ModelScope 源)
./ocr-server --model=server --threads=$(nproc) --det-side=960
```

- 字典(`ppocr_keys_v1.txt`)和方向分类模型与 mobile 版通用,脚本会自动复用 `models/` 里的
- **务必配 `--threads=`**:mobile 版 4 线程就跑满了,server 版是计算密集的大模型,线程数直接决定耗时
- **建议 `--det-side=960`**:server 检测模型本身更强,960 的检出效果约等于 mobile 1288,耗时能省一半
- 实测(24 线程 CPU,1708×2560 截图、5 行文字):mobile **0.7 秒**;server **13.1 秒**(检测 4.8s + 识别约 1.8s/行),峰值内存 347MB → **1422MB**
- 精度收益只出现在**模糊、压缩重、小字、复杂排版**上;清晰截图两者字面结果基本一致(我手上样本里 mobile 已经全对)。建议先拿你自己的难图 A/B 再决定要不要长期开
- `models/server/` 和 `models/` 可以共存,`--model=server` / 默认 随时切换,重启生效

A/B 对比同一张图(两个进程并存,注意端口和超时):

```bash
./ocr-server 8080 &
./ocr-server 8081 --model=server --threads=$(nproc) --det-side=960 &
cd /www/imgs && python3 -m http.server 9000 &      # 把待测图片目录挂出来
for p in 8080 8081; do
  curl -s --max-time 60 -X POST "localhost:$p/ocr" \
       -d '{"url":"http://127.0.0.1:9000/a.jpg"}'; echo "  <- $p"
done
```


## 六、常见问题

**启动报"加载模型失败"或 libonnxruntime.so 找不到**
```bash
ls lib/ models/          # 应有 libonnxruntime.so* 和 3 个 onnx + 1 个 txt
./ocr-server --selftest  # 看具体报错
ldd lib/libonnxruntime.so | grep 'not found'   # 检查依赖
```

**onnxruntime 从哪来**:NuGet 官方包 `Microsoft.ML.OnnxRuntime`(微软发布渠道,内含 linux-x64 动态库与 C 头文件),要求系统 glibc ≥ 2.28;CentOS 7 裸机不满足,请用 Docker。

**PyPI / github 下载慢或失败**:脚本已内置多版本重试;仍失败时按脚本尾部的"手动方案"在别的机器下载后传上去。

**识别速度**:CPU 上 mobile 版单张普通截图约 0.5~2 秒(取决于图片大小和 `--det-side`);server 版 2~15 秒。识别是串行的,并发出图片时排队处理。

**内存占用**:mobile 版常驻约 300MB(模型加载后);server 版约 1.5GB,小内存服务器(1G/2G)别开 server 版。小内存机器建议加 swap。

**想换更新/其他模型**:只要名字里带 det/rec/cls 的 PP-OCR 系列 onnx(RapidOCR 转换版都行),放 models/ 重启即可;rec 模型要配套对应字典 txt。

**GIF / 动图报"图片解码失败: 格式=gif"**:旧版本依赖系统 OpenCV,而 Rocky/CentOS 的 `opencv-imgcodecs` 编译时关掉了 GIF,`cv::imdecode` 对 GIF89a 直接返回空。现在程序自带一个极简 GIF 解码器(取第一帧、支持透明/交错/局部调色板),重编译后自动生效,日志里会多一个 `(gif首帧)` 标记。多帧动图只认第一帧,不再报 500。

**一行字只认出后半截 / 拼出半截结果**(如 `Lv.70 欧皇是一枝花` 只返回 `技`,或 `Lv.70欧皇是— 枝花` 两截):游戏名字条、等级条常带描边和发光,检测阶段会被拆成好几个碎框,分别识别再拼起来就散了。现在检测后处理会把**同基线、行高相近、水平间隔小于一个行高**的相邻横排框并成一个框再识别(竖排/旋转框不参与),日志 stats 里会多一个 `merge=N` 表示这轮合并了几次。并完之后仍不对,说明是描边吃掉了笔画:小图(最长边 < 960)已默认放大 1.5 倍再检测,可再试 `--upscale=2`;`--det-dump` 能把检测阶段每个候选框的面积/置信度/丢弃原因打出来,用来判断是「没检出」还是「框住了但认错」。

**同一张图,服务器和本机结果不一样**:先用 `"debug":1` 拿服务器上的 `lines`(框坐标+置信度),再在本机 `./ocr-server --ocr-file=同一张图` 跑一遍对比。两种情况:
- 服务器**少了一个框** → 检测阶段没框到(通常是字太小/对比度低),调 `--det-side` 或放大原图;
- 服务器有框但文字不同 → 识别阶段问题,看该框的 `s`(置信度)是否偏低。
两边的 `hash=` 必须一致,不一致说明下载到的不是同一份字节(QQ CDN 的 rkey 过期会返回错误页,或图被转码)。

**准确率不够怎么办(按性价比排序)**:
1. **先确认线上跑的是最新二进制**。旧版有个"检测框坐标不换算回原图"的 bug:只要图片宽高不是 32 的倍数(几乎每张图都是),框就会整体偏移几个像素,表现为**整段串字**——"确认"→"确铁"、"取消"→"收清"、"请勿恶意同时"→"请方息息同的"。`ls -l ocr-server` 看编译时间,或改完代码后 `bash build.sh && systemctl restart ocr-server`。
2. **`--det-side` 调大**:小字密集的长截图(如 1080×2400)用 1600/1920,检测阶段才看得清;默认 1288 是速度与精度的平衡点。
3. **`--min-score=0.6`**:花背景照片、表情包这类图会吐出零星垃圾字,加这个参数把低置信度行过滤掉,观感提升明显。
4. **竖排/旋转文字**:已支持"原样/顺时针/逆时针"三方向择优(每行多跑两次识别,只对高的框生效)。整张图侧躺 90° 的情况仍建议发送前摆正。
5. **换 server 版模型**:注意它**不是无脑更准**。实测清晰图两者字面一致,它只在"行首行尾的 ] ) 等细符号""极小字"上偶尔多认对一两个字符,代价是慢 10~30 倍(见上文实测表)。仅当你 A/B 过自己的难图、确认确实更准,才值得长期开。
6. 手写、艺术字、严重模糊、极小图(缩略图)属于模型能力边界,调参解决不了,只能上更大模型或专门模型。

**日志出现 `text_len=0`(200 但没文字)**:看同一行里的 `size=宽x高 boxes=N`。
- `boxes=0`:检测阶段就没框到文字。表情包、纯图、二维码、截图里没有文字都属于正常;若图确实有字但 boxes=0,把 `--det-side` 调大(如 1600)再试。
- `boxes>0` 但文本为空:文字太小或太模糊。小于 320px 的图会自动放大再检测,仍失败基本是分辨率不够。

**日志出现 `OCR 失败(HTTP 500) 图片解码失败: ...`**:说明下载回来的字节不是可解码的图片,错误信息里带 `content-type / 大小 / 格式 / 头部`:
- `格式=html/xml` 或 `json`:链接过期或被鉴权拦截,返回的是错误页(QQ/微信 CDN 的 `rkey` 有有效期,拿到链接要尽快用)。
- `格式=webp/gif/heif`:格式对,但系统 OpenCV 没编该解码器,装带 webp/gif 的 opencv 或用 Docker 镜像。
- `大小=0B`:对方服务器返回了空内容,重试或换链接。

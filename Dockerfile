# ============================================================
# 多阶段构建:Rocky Linux 9(预编译 onnxruntime 要求 glibc >= 2.28)
# 运行镜像只装 OpenCV 运行库;镜像在任何有 Docker 的宿主机上都能跑
# ============================================================

# ---------- 编译阶段 ----------
FROM rockylinux:9 AS build

# 注意:基础镜像自带 curl-minimal(含 libcurl 与 curl 命令),装 curl 会与之冲突;
# 编译只需要 libcurl-devel 头文件
RUN dnf install -y dnf-plugins-core epel-release \
 && dnf config-manager --set-enabled crb \
 && dnf install -y gcc gcc-c++ make libcurl-devel unzip python3 pkgconfig opencv-devel \
 && dnf clean all

WORKDIR /src
COPY . .
# build.sh = 下载 onnxruntime + 模型 + 编译 + 自检
RUN bash build.sh

# ---------- 运行阶段 ----------
FROM rockylinux:9

# opencv 运行库在 CRB 仓库里,需要先启用(opencv-core 只装运行库,不带 GUI 依赖)
RUN dnf install -y dnf-plugins-core epel-release \
 && dnf config-manager --set-enabled crb \
 && { dnf install -y opencv-core || dnf install -y opencv; } \
 && dnf clean all

WORKDIR /app
COPY --from=build /src/ocr-server .
COPY --from=build /src/lib    ./lib
COPY --from=build /src/models ./models

EXPOSE 8080
ENTRYPOINT ["./ocr-server"]
CMD ["8080"]

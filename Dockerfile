# ============================================================
# 多阶段构建:在 CentOS 7 里编译(glibc 2.17,产物兼容几乎所有 x86_64 Linux)
# 运行镜像只装 OpenCV 运行库
# ============================================================

# ---------- 编译阶段 ----------
FROM centos:7 AS build

# CentOS 7 已停止维护,yum 源切到 vault 归档
RUN sed -i -e 's|^mirrorlist=|#mirrorlist=|g' \
           -e 's|^#baseurl=http://mirror.centos.org|baseurl=http://vault.centos.org|g' \
           /etc/yum.repos.d/CentOS-*.repo \
 && yum install -y epel-release \
 && sed -i -e 's|^metalink=|#metalink=|g' \
           -e 's|^#baseurl=http://download.fedoraproject.org/pub/epel|baseurl=https://archives.fedoraproject.org/pub/archive/epel|g' \
           /etc/yum.repos.d/epel*.repo \
 && yum install -y gcc gcc-c++ make curl curl-devel unzip python3 pkgconfig opencv-devel \
 && yum clean all

WORKDIR /src
COPY . .
# build.sh = 下载 onnxruntime + 模型 + 编译 + 自检
RUN bash build.sh

# ---------- 运行阶段 ----------
FROM centos:7

RUN sed -i -e 's|^mirrorlist=|#mirrorlist=|g' \
           -e 's|^#baseurl=http://mirror.centos.org|baseurl=http://vault.centos.org|g' \
           /etc/yum.repos.d/CentOS-*.repo \
 && yum install -y opencv \
 && yum clean all

WORKDIR /app
COPY --from=build /src/ocr-server .
COPY --from=build /src/lib    ./lib
COPY --from=build /src/models ./models

EXPOSE 8080
ENTRYPOINT ["./ocr-server"]
CMD ["8080"]

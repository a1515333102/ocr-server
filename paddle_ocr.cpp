// ============================================================
// paddle_ocr.cpp — PaddleOCR(PP-OCRv4)ONNX 推理
//
// 流程与 PaddleOCR 官方 C++ 预测流程一致:
//   1. det : DBNet 文本检测,输出概率图 → 二值化 → 找轮廓 →
//            minAreaRect + unclip 扩框 → 透视裁剪出文本行
//   2. cls : 方向分类,倒置的文本行旋转 180°(模型可选)
//   3. rec : CRNN 识别 + CTC 解码(字典 ppocr_keys_v1.txt)
//
// 运行库:onnxruntime(ort_fetch.sh 下载),模型:models/(models_fetch.sh 下载)
// 兼容 OpenCV 2.x/3.x/4.x 与 onnxruntime >= 1.12,老 gcc(CentOS7)可编译
// ============================================================

#include "paddle_ocr.h"
#include "gif_decode.h"

#include <onnxruntime_c_api.h>

#include <opencv2/core/version.hpp>
#ifdef CV_VERSION_EPOCH
// OpenCV 2.x:头文件按 模块/模块.hpp 组织,imdecode 在 highgui
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#else
// OpenCV 3.x / 4.x
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

namespace {

const OrtApi* ort = nullptr;
OrtEnv* g_env = nullptr;
OrtMemoryInfo* g_mem = nullptr;
OrtSession* g_det = nullptr;
OrtSession* g_cls = nullptr;
OrtSession* g_rec = nullptr;
std::string g_det_in, g_det_out, g_cls_in, g_cls_out, g_rec_in, g_rec_out;
std::vector<std::string> g_dict;
std::mutex g_mutex;
int g_det_limit = 960;
float g_min_score = 0.0f;  // 低于该置信度的文本行丢弃(0 = 不过滤)
float g_upscale = 1.0f;    // 小图(最长边小于 det-side)放大倍数,1 = 不放大
bool g_det_dump = false;   // 打印检测阶段候选框(排查漏框/串字用)
int g_threads = 4;         // onnxruntime 线程数;server 大模型设成核数收益明显
bool g_ready = false;

// 与 PaddleOCR 默认参数保持一致
const float kDetThresh = 0.30f;   // 概率图二值化阈值 det_db_thresh
const float kBoxThresh = 0.50f;   // 文本框置信度阈值 det_db_box_thresh
const float kUnclip = 1.5f;       // 框扩张比例 det_db_unclip_ratio
const int kRecH = 48;             // rec 输入高度
const int kRecMinW = 13;          // rec 最小宽度
const int kRecPadW = 320;         // rec 宽度下限(不足补零)
const int kRecMaxW = 1600;        // rec 宽度上限(超长文本行)
const float kClsThresh = 0.9f;    // 方向分类置信度阈值

// 老版 OpenCV(2.4)叫 CV_*,4.x 已移除;数值历代稳定,直接自定义,兼容 2.4~4.x
const int kFindContoursMode = 1;    // RETR_LIST
const int kFindContoursMethod = 2;  // CHAIN_APPROX_SIMPLE
const int kImreadColor = 1;         // LOAD_IMAGE_COLOR / IMREAD_COLOR

void SetErr(const OrtStatus* st, std::string& err, const std::string& what) {
  if (st) {
    err = what + ": " + ort->GetErrorMessage(st);
    ort->ReleaseStatus(const_cast<OrtStatus*>(st));
  }
}

// ---------------- onnxruntime 基础封装 ----------------

static bool MakeSession(const std::string& path, OrtSession** out_s,
                        std::string& in_name, std::string& out_name,
                        std::string& err) {
  OrtSessionOptions* opt = nullptr;
  const OrtStatus* st = ort->CreateSessionOptions(&opt);
  if (st) {
    SetErr(st, err, "创建会话选项失败");
    return false;
  }
  ort->SetIntraOpNumThreads(opt, g_threads > 0 ? g_threads : 4);
  // 图优化级别默认已是最高(ORT_ENABLE_ALL),无需再设置
  st = ort->CreateSession(g_env, path.c_str(), opt, out_s);
  ort->ReleaseSessionOptions(opt);
  if (st) {
    SetErr(st, err, "加载模型失败 " + path);
    return false;
  }

  OrtAllocator* al = nullptr;
  char* a = nullptr;
  char* b = nullptr;
  st = ort->CreateAllocator(*out_s, g_mem, &al);
  if (st) {
    SetErr(st, err, "创建分配器失败");
    return false;
  }
  bool ok = true;
  st = ort->SessionGetInputName(*out_s, 0, al, &a);
  if (!st) st = ort->SessionGetOutputName(*out_s, 0, al, &b);
  if (st) {
    SetErr(st, err, "读取模型输入输出名失败");
    ok = false;
  } else {
    in_name = a;
    out_name = b;
  }
  if (a) al->Free(al, a);
  if (b) al->Free(al, b);
  ort->ReleaseAllocator(al);
  return ok;
}

// 单输入单输出模型推理
static bool RunSession(OrtSession* s, const std::string& in_name,
                       const std::vector<float>& data,
                       const std::vector<int64_t>& shape,
                       const std::string& out_name, std::vector<float>& out,
                       std::vector<int64_t>& oshape, std::string& err) {
  out.clear();
  oshape.clear();
  size_t total = 1;
  for (size_t i = 0; i < shape.size(); ++i) total *= (size_t)shape[i];
  if (data.size() < total) {
    err = "输入数据不足";
    return false;
  }

  OrtValue* in = nullptr;
  const OrtStatus* st = ort->CreateTensorWithDataAsOrtValue(
      g_mem, (void*)data.data(), total * sizeof(float), shape.data(),
      shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in);
  if (st) {
    SetErr(st, err, "创建输入张量失败");
    return false;
  }

  const char* ins[1] = {in_name.c_str()};
  const char* outs[1] = {out_name.c_str()};
  OrtValue* ov = nullptr;
  st = ort->Run(s, nullptr, ins, (const OrtValue* const*)&in, 1, outs, 1, &ov);
  ort->ReleaseValue(in);
  if (st) {
    SetErr(st, err, "推理失败");
    return false;
  }

  OrtTensorTypeAndShapeInfo* info = nullptr;
  st = ort->GetTensorTypeAndShape(ov, &info);
  if (st) {
    SetErr(st, err, "读取输出形状失败");
    ort->ReleaseValue(ov);
    return false;
  }
  size_t dn = 0;
  ort->GetDimensionsCount(info, &dn);
  oshape.resize(dn);
  ort->GetDimensions(info, oshape.data(), dn);
  ort->ReleaseTensorTypeAndShapeInfo(info);

  size_t count = 1;
  for (size_t i = 0; i < oshape.size(); ++i)
    count *= (size_t)(oshape[i] < 0 ? 0 : oshape[i]);

  float* p = nullptr;
  st = ort->GetTensorMutableData(ov, (void**)&p);
  if (st) {
    SetErr(st, err, "读取输出数据失败");
    ort->ReleaseValue(ov);
    return false;
  }
  out.assign(p, p + count);
  ort->ReleaseValue(ov);
  return true;
}

// ---------------- 图像工具 ----------------

// HWC(BGR uchar)→ CHW float,按通道 mean/std 归一化
static void NormalizeChw(const cv::Mat& img, const float mean[3],
                         const float stdv[3], std::vector<float>& out) {
  int H = img.rows, W = img.cols;
  out.resize((size_t)3 * H * W);
  for (int c = 0; c < 3; ++c) {
    float* plane = &out[(size_t)c * H * W];
    for (int y = 0; y < H; ++y) {
      const uchar* row = img.ptr<uchar>(y) + c;  // BGR 交错存储
      float* dst = plane + (size_t)y * W;
      for (int x = 0; x < W; ++x)
        dst[x] = (row[(size_t)x * 3] / 255.0f - mean[c]) / stdv[c];
    }
  }
}

// 四点排序为 左上、右上、右下、左下
static void OrderPoints(cv::Point2f p[4]) {
  cv::Point2f q[4];
  int tl = 0, tr = 0, br = 0, bl = 0;
  float minS = 1e30f, maxS = -1e30f, minD = 1e30f, maxD = -1e30f;
  for (int i = 0; i < 4; ++i) {
    float s = p[i].x + p[i].y, d = p[i].x - p[i].y;
    if (s < minS) { minS = s; tl = i; }
    if (s > maxS) { maxS = s; br = i; }
    if (d < minD) { minD = d; bl = i; }
    if (d > maxD) { maxD = d; tr = i; }
  }
  q[0] = p[tl]; q[1] = p[tr]; q[2] = p[br]; q[3] = p[bl];
  for (int i = 0; i < 4; ++i) p[i] = q[i];
}

// 文本框内概率图的平均得分
static float BoxScore(const cv::Mat& pmap, const cv::Point2f pts[4]) {
  std::vector<cv::Point> poly;
  for (int i = 0; i < 4; ++i)
    poly.push_back(cv::Point((int)lrint(pts[i].x), (int)lrint(pts[i].y)));
  cv::Rect rc = cv::boundingRect(poly) &
                cv::Rect(0, 0, pmap.cols, pmap.rows);
  if (rc.width < 1 || rc.height < 1) return 0.0f;
  cv::Mat mask = cv::Mat::zeros(rc.height, rc.width, CV_8UC1);
  cv::Point poly2[4];
  for (int i = 0; i < 4; ++i)
    poly2[i] = cv::Point((int)lrint(pts[i].x) - rc.x,
                         (int)lrint(pts[i].y) - rc.y);
  const cv::Point* ppts[1] = {poly2};
  int npts[1] = {4};
  cv::fillPoly(mask, ppts, npts, 1, cv::Scalar(1));
  return (float)cv::mean(pmap(rc), mask)[0];
}

// 按四点透视裁剪出文本行
// 竖排(高>1.5宽)不在这里猜方向:交给上层「横/顺时针/逆时针」三个候选择优,
// 因为字被转 90° 时顺时针和逆时针各对应一种排版,只试一个方向必然有一半是反的
static cv::Mat WarpCrop(const cv::Mat& img, const cv::Point2f pts[4]) {
  auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
    float dx = a.x - b.x, dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
  };
  int W = (int)std::max(dist(pts[0], pts[1]), dist(pts[3], pts[2]));
  int H = (int)std::max(dist(pts[0], pts[3]), dist(pts[1], pts[2]));
  if (W < 3 || H < 3) return cv::Mat();

  cv::Point2f src[4] = {pts[0], pts[1], pts[2], pts[3]};
  cv::Point2f dst[4] = {cv::Point2f(0, 0), cv::Point2f((float)(W - 1), 0),
                        cv::Point2f((float)(W - 1), (float)(H - 1)),
                        cv::Point2f(0, (float)(H - 1))};
  cv::Mat M = cv::getPerspectiveTransform(src, dst);
  cv::Mat crop;
  cv::warpPerspective(img, crop, M, cv::Size(W, H), cv::INTER_LINEAR,
                      cv::BORDER_REPLICATE);
  return crop;
}

// ---------------- 1. 文本检测 det ----------------

static void DetPreprocess(const cv::Mat& img, cv::Mat& out) {
  double ratio = 1.0;
  int m = std::max(img.rows, img.cols);
  if (m > g_det_limit) ratio = (double)g_det_limit / m;
  int rh = (int)llround(img.rows * ratio);
  int rw = (int)llround(img.cols * ratio);
  rh = std::max(32, ((rh + 15) / 32) * 32);  // 尺寸取 32 的倍数
  rw = std::max(32, ((rw + 15) / 32) * 32);
  cv::resize(img, out, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);
}

// 概率图 → 文本行裁剪图列表
// 注意:prob 与 W/H 是「检测输入图」的尺寸,而 img 是原图,
// 两者之间做过缩放(ratio + 32 对齐),框坐标必须换算回原图才能裁对位置
static void DetPost(const cv::Mat& img, const float* prob, int H, int W,
                    std::vector<cv::Mat>& crops,
                    std::vector<cv::Rect>* rects = NULL,
                    int* merged_out = NULL) {
  const float sx = (float)img.cols / (float)std::max(W, 1);
  const float sy = (float)img.rows / (float)std::max(H, 1);
  cv::Mat pmap(H, W, CV_32F, (void*)prob);
  cv::Mat bin, bin8;
  cv::threshold(pmap, bin, kDetThresh, 1.0, cv::THRESH_BINARY);
  bin.convertTo(bin8, CV_8U, 255.0);

  std::vector<std::vector<cv::Point> > contours;
  cv::findContours(bin8, contours, kFindContoursMode, kFindContoursMethod);

  struct DetLine {
    cv::Point2f origin;
    cv::Mat crop;
    cv::Rect rect;
  };
  std::vector<DetLine> lines;
  int dump_id = 0;
  for (size_t i = 0; i < contours.size(); ++i) {
    const std::vector<cv::Point>& c = contours[i];
    if (c.size() < 4) continue;
    if (cv::contourArea(c) < 6.0) continue;

    cv::RotatedRect rrect = cv::minAreaRect(c);
    cv::Point2f rp[4];
    rrect.points(rp);
    const float sc = BoxScore(pmap, rp);
    if (g_det_dump) {
      // 坐标按原图尺度打印,方便和 debug 输出里的 x/y/w/h 对照
      fprintf(stderr,
              "[det] #%d 面积=%.0f 置信度=%.3f 中心=(%.0f,%.0f) 边长=%.0fx%.0f%s\n",
              ++dump_id, cv::contourArea(c), sc, rrect.center.x * sx,
              rrect.center.y * sy, rrect.size.width * sx,
              rrect.size.height * sy, sc < kBoxThresh ? "  ← 丢弃:置信度不足" : "");
    }
    if (sc < kBoxThresh) continue;

    // unclip:按官方公式 d = area * ratio / perimeter 把框往外扩
    std::vector<cv::Point2f> rpoly(rp, rp + 4);
    double peri = cv::arcLength(rpoly, true);
    double d = rrect.size.area() * kUnclip / std::max(peri, 1.0);
    cv::Size2f ns((float)(rrect.size.width + 2.0 * d),
                  (float)(rrect.size.height + 2.0 * d));
    if (ns.width < 4.0f || ns.height < 4.0f) continue;

    cv::RotatedRect box(rrect.center, ns, rrect.angle);
    cv::Point2f bp[4];
    box.points(bp);
    // 检测输入图坐标 → 原图坐标
    for (int k = 0; k < 4; ++k) {
      bp[k].x *= sx;
      bp[k].y *= sy;
    }
    OrderPoints(bp);

    cv::Mat crop = WarpCrop(img, bp);
    if (!crop.empty()) {
      DetLine dl;
      dl.origin = bp[0];
      dl.crop = crop;
      // 外接矩形裁到原图范围内(调试输出用)
      int x0 = (int)std::floor(std::min(std::min(bp[0].x, bp[1].x),
                                        std::min(bp[2].x, bp[3].x)));
      int y0 = (int)std::floor(std::min(std::min(bp[0].y, bp[1].y),
                                        std::min(bp[2].y, bp[3].y)));
      int x1 = (int)std::ceil(std::max(std::max(bp[0].x, bp[1].x),
                                       std::max(bp[2].x, bp[3].x)));
      int y1 = (int)std::ceil(std::max(std::max(bp[0].y, bp[1].y),
                                       std::max(bp[2].y, bp[3].y)));
      x0 = std::max(0, std::min(x0, img.cols - 1));
      y0 = std::max(0, std::min(y0, img.rows - 1));
      x1 = std::max(x0 + 1, std::min(x1, img.cols));
      y1 = std::max(y0 + 1, std::min(y1, img.rows));
      dl.rect = cv::Rect(x0, y0, x1 - x0, y1 - y0);
      // 贴边的细碎块(截图边缘的图标、边框、发光)放大检测后常被认成一个字
      // (例如左边缘 10x16 的色块被读成"租")。只丢弃「贴着边 且 明显不是一行字」的:
      // 宽高都小于图宽/图高的 6%,真正的边缘文字(竖标签、贴边标题)不受影响。
      const bool on_edge = dl.rect.x <= 2 || dl.rect.y <= 2 ||
                           dl.rect.x + dl.rect.width >= img.cols - 2 ||
                           dl.rect.y + dl.rect.height >= img.rows - 2;
      if (on_edge && dl.rect.width < img.cols * 0.06 &&
          dl.rect.height < img.rows * 0.06)
        continue;
      lines.push_back(dl);
    }
  }

  // 同一行的碎片合并:游戏 UI 的名字/等级条常被描边、发光、渐变切成两三截,
  // 例如 "Lv.70 欧皇是一枝花" 会被检成 "Lv.70 欧皇是—" + "枝花" 两个框,
  // 分别识别再拼起来就会得到 "Lv.70欧皇是— 枝花" 这种半截结果。
  // 规则:两个横排框在同一基线上、行高相近、水平间隔不到一个行高 → 并成一个框,
  // 让识别模型一次读完。竖排/旋转框(高 > 宽)不参与合并,避免把两列竖排并成一行。
  int merged = 0;
  for (bool again = true; again;) {
    again = false;
    for (size_t i = 0; i < lines.size() && !again; ++i) {
      for (size_t j = i + 1; j < lines.size(); ++j) {
        const cv::Rect& a = lines[i].rect;
        const cv::Rect& b = lines[j].rect;
        if (a.width < a.height * 1.2f || b.width < b.height * 1.2f) continue;
        const int h = std::max(a.height, b.height);
        if (std::min(a.height, b.height) < h * 0.6f) continue;
        const float cya = a.y + a.height * 0.5f;
        const float cyb = b.y + b.height * 0.5f;
        if (std::fabs(cya - cyb) > h * 0.45f) continue;
        const int gap = std::max(a.x, b.x) -
                        std::min(a.x + a.width, b.x + b.width);
        if (gap > h * 0.8f) continue;
        const cv::Rect u = a | b;  // 并集
        const double amax = std::max((double)a.area(), (double)b.area());
        if ((double)u.area() > 4.0 * amax) continue;  // 并出来太方,肯定不是一行
        cv::Mat nc = img(u).clone();
        if (nc.empty()) continue;
        lines[i].rect = u;
        lines[i].crop = nc;
        lines[i].origin = cv::Point2f((float)u.x, (float)u.y);
        lines.erase(lines.begin() + (long)j);
        ++merged;
        again = true;
        break;
      }
    }
  }

  // 按阅读顺序排(先上后下,同行的先左后右)
  std::sort(lines.begin(), lines.end(), [](const DetLine& a, const DetLine& b) {
    if (std::fabs(a.origin.y - b.origin.y) > 10.0f)
      return a.origin.y < b.origin.y;
    return a.origin.x < b.origin.x;
  });
  crops.clear();
  if (rects) rects->clear();
  if (merged_out) *merged_out = merged;
  for (size_t i = 0; i < lines.size(); ++i) {
    crops.push_back(lines[i].crop);
    if (rects) rects->push_back(lines[i].rect);
  }
}

// ---------------- 2. 方向分类 cls ----------------

static bool ClsIsUpsideDown(const cv::Mat& crop) {
  if (!g_cls || crop.rows < 2 || crop.cols < 2) return false;
  double ratio = (double)crop.cols / (double)crop.rows;
  int rw = (int)std::ceil(48.0 * ratio);
  if (rw < kRecMinW) rw = kRecMinW;
  if (rw > 192) rw = 192;
  cv::Mat resized;
  cv::resize(crop, resized, cv::Size(rw, 48), 0, 0, cv::INTER_LINEAR);
  cv::Mat pad(48, 192, CV_8UC3, cv::Scalar(0, 0, 0));
  resized.copyTo(pad(cv::Rect(0, 0, rw, 48)));

  const float mean[3] = {0.5f, 0.5f, 0.5f};
  const float stdv[3] = {0.5f, 0.5f, 0.5f};
  std::vector<float> input;
  NormalizeChw(pad, mean, stdv, input);

  std::vector<float> out;
  std::vector<int64_t> oshape;
  std::string e;
  if (!RunSession(g_cls, g_cls_in, input, {1, 3, 48, 192}, g_cls_out, out,
                  oshape, e))
    return false;
  if (out.size() < 2) return false;
  float mx = std::max(out[0], out[1]);
  float e0 = std::exp(out[0] - mx), e1 = std::exp(out[1] - mx);
  return e1 / (e0 + e1) > kClsThresh;  // 类别 1 = 倒置
}

// ---------------- 3. 文本识别 rec ----------------

static std::string CtcDecode(const float* data, int T, int C) {
  std::string s;
  int prev = -1;
  for (int t = 0; t < T; ++t) {
    const float* row = data + (size_t)t * C;
    int best = 0;
    float bv = row[0];
    for (int c = 1; c < C; ++c)
      if (row[c] > bv) { bv = row[c]; best = c; }
    if (best != prev && best != 0) {  // 0 是 CTC blank
      if (best - 1 < (int)g_dict.size())
        s += g_dict[best - 1];
      else if (best == (int)g_dict.size() + 1)
        s += ' ';
    }
    prev = best;
  }
  return s;
}

static std::string RecLine(const cv::Mat& crop, std::string& err,
                           float* score = nullptr) {
  // 检测框按轮廓 unclip 出来的,行首/行尾的细符号(]、)、1 等)常常正好压在框边上被切掉。
  // 先向外补一点边(复制边缘像素),给识别模型上下文,这类边角符号就能救回来。
  // 补边量按行高取(约 9% 行高),图放大/缩小时相对比例不变——固定 2px 在大图上
  // 相当于没补,小图上又补得太多。
  cv::Mat padded;
  const cv::Mat* src = &crop;
  if (crop.cols > 8 && crop.rows > 8) {
    const int pad_x = std::max(2, (int)llround(crop.rows * 0.09));
    const int pad_y = std::max(1, (int)llround(crop.rows * 0.045));
    cv::copyMakeBorder(crop, padded, pad_y, pad_y, pad_x, pad_x,
                       cv::BORDER_REPLICATE);
    src = &padded;
  }

  double ratio = (double)src->cols / (double)src->rows;
  int rw = (int)std::ceil(kRecH * ratio);
  if (rw < kRecMinW) rw = kRecMinW;
  if (rw > kRecMaxW) rw = kRecMaxW;

  cv::Mat resized;
  cv::resize(*src, resized, cv::Size(rw, kRecH), 0, 0, cv::INTER_LINEAR);

  int W = std::max(rw, kRecPadW);
  cv::Mat pad(kRecH, W, CV_8UC3, cv::Scalar(0, 0, 0));
  resized.copyTo(pad(cv::Rect(0, 0, rw, kRecH)));

  const float mean[3] = {0.5f, 0.5f, 0.5f};
  const float stdv[3] = {0.5f, 0.5f, 0.5f};
  std::vector<float> input;
  NormalizeChw(pad, mean, stdv, input);

  std::vector<float> out;
  std::vector<int64_t> oshape;
  if (!RunSession(g_rec, g_rec_in, input, {1, 3, kRecH, W}, g_rec_out, out,
                  oshape, err))
    return "";
  if (oshape.size() != 3) {
    err = "rec 输出维度异常";
    return "";
  }
  const int T = (int)oshape[1];
  const int C = (int)oshape[2];
  if (score) {  // 置信度 = 每帧最大概率的均值(与 PaddleOCR 一致)
    double sum = 0.0;
    for (int t = 0; t < T; ++t) {
      const float* row = out.data() + (size_t)t * C;
      float mx = row[0];
      for (int c = 1; c < C; ++c)
        if (row[c] > mx) mx = row[c];
      sum += mx;
    }
    *score = (float)(sum / (T > 0 ? T : 1));
  }
  return CtcDecode(out.data(), T, C);
}

// 字典兜底:枚举 rec 模型元数据的全部自定义键,把值超长(>4000 字符)的当作字典
// (不同转换工具内嵌字典的键名不同,但字典一定是超长文本,无需猜键名)
static bool LoadDictFromModel(OrtSession* rec, std::string& err) {
  OrtModelMetadata* meta = nullptr;
  const OrtStatus* st = ort->SessionGetModelMetadata(rec, &meta);
  if (st) {
    SetErr(st, err, "读取 rec 模型元数据失败");
    return false;
  }
  OrtAllocator* al = nullptr;
  st = ort->CreateAllocator(rec, g_mem, &al);
  if (st) {
    SetErr(st, err, "创建分配器失败");
    ort->ReleaseModelMetadata(meta);
    return false;
  }

  char** keys = nullptr;
  int64_t key_count = 0;
  st = ort->ModelMetadataGetCustomMetadataMapKeys(meta, al, &keys, &key_count);
  if (st) {
    ort->ReleaseStatus(const_cast<OrtStatus*>(st));
    st = nullptr;
    key_count = 0;
  }
  if (key_count <= 0) {
    std::cerr << "[dict] 模型元数据里没有任何自定义键" << std::endl;
  } else {
    std::cerr << "[dict] 模型元数据自定义键(" << key_count << " 个):";
    for (int64_t i = 0; i < key_count; ++i)
      std::cerr << " " << (keys[i] ? keys[i] : "?");
    std::cerr << std::endl;
  }

  std::string content;
  for (int64_t i = 0; i < key_count && content.empty(); ++i) {
    if (!keys[i]) continue;
    char* v = nullptr;
    st = ort->ModelMetadataLookupCustomMetadataMap(meta, al, keys[i], &v);
    if (st) {
      ort->ReleaseStatus(const_cast<OrtStatus*>(st));
      st = nullptr;
      continue;
    }
    if (v) {
      size_t len = strlen(v);
      if (len > 4000) {  // 字典一定是超长文本(6623 个字符 ≈ 20KB)
        content.assign(v, len);
        std::cerr << "[dict] 采用键: " << keys[i] << "(长度 " << len << ")"
                  << std::endl;
      }
      al->Free(al, v);
    }
  }
  if (keys) {
    for (int64_t i = 0; i < key_count; ++i) al->Free(al, keys[i]);
    al->Free(al, keys);
  }
  ort->ReleaseAllocator(al);
  ort->ReleaseModelMetadata(meta);

  if (content.empty()) return true;  // 交给上层统一报“字典为空”

  size_t beg = 0;
  while (beg <= content.size()) {
    size_t nl = content.find('\n', beg);
    std::string line = content.substr(beg, nl == std::string::npos
                                             ? std::string::npos
                                             : nl - beg);
    while (!line.empty() && line[line.size() - 1] == '\r')
      line.erase(line.size() - 1);
    g_dict.push_back(line);  // 空行也占位,保证索引对齐
    if (nl == std::string::npos) break;
    beg = nl + 1;
  }
  return true;
}

// 字节头 → 格式名(解码失败时用来区分「格式不支持」和「根本不是图片」)
static std::string SniffFormat(const std::vector<unsigned char>& b) {
  if (b.empty()) return "空内容";
  const unsigned char* p = b.data();
  size_t n = b.size();
  if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF) return "jpeg";
  if (n >= 8 && p[0] == 0x89 && p[1] == 'P' && p[2] == 'N' && p[3] == 'G')
    return "png";
  if (n >= 3 && p[0] == 'G' && p[1] == 'I' && p[2] == 'F') return "gif";
  if (n >= 2 && p[0] == 'B' && p[1] == 'M') return "bmp";
  if (n >= 12 && memcmp(p, "RIFF", 4) == 0 && memcmp(p + 8, "WEBP", 4) == 0)
    return "webp";
  if (n >= 12 && memcmp(p + 4, "ftyp", 4) == 0) {
    std::string brand((const char*)p + 8, 4);
    for (size_t i = 0; i < brand.size(); ++i)
      if (brand[i] < 0x20 || brand[i] > 0x7E) brand[i] = '?';
    return "heif/avif(ftyp=" + brand + ")";
  }
  if (n >= 4 && memcmp(p, "II*\0", 4) == 0) return "tiff";
  if (n >= 4 && memcmp(p, "MM\0*", 4) == 0) return "tiff";
  if (p[0] == '<') return "html/xml(不是图片)";
  if (p[0] == '{' || p[0] == '[') return "json(不是图片)";
  return "未知";
}

// 前若干字节的十六进制,便于人工核对
static std::string HexHead(const std::vector<unsigned char>& b, size_t n) {
  static const char* kHex = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n && i < b.size(); ++i) {
    if (!s.empty()) s += ' ';
    s += kHex[b[i] >> 4];
    s += kHex[b[i] & 0x0F];
  }
  return s;
}

}  // namespace

// ---------------- 对外接口 ----------------

bool PaddleOcrInit(const OcrParams& p, std::string& err) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_ready) return true;

  g_det_limit = p.det_limit_side;
  g_min_score = p.min_score;
  g_upscale = p.upscale;
  g_det_dump = p.det_dump;
  g_threads = p.threads > 0 ? p.threads : 4;

  ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  if (!ort) {
    err = "无法获取 onnxruntime API";
    return false;
  }
  const OrtStatus* st = ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "ocr-server", &g_env);
  if (st) {
    SetErr(st, err, "初始化 onnxruntime 环境失败");
    return false;
  }
  st = ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &g_mem);
  if (st) {
    SetErr(st, err, "创建内存信息失败");
    return false;
  }

  if (!MakeSession(p.det_model, &g_det, g_det_in, g_det_out, err)) return false;
  if (!MakeSession(p.rec_model, &g_rec, g_rec_in, g_rec_out, err)) return false;
  if (!p.cls_model.empty()) {
    std::string e2;
    if (!MakeSession(p.cls_model, &g_cls, g_cls_in, g_cls_out, e2)) {
      // cls 是可选的,失败不阻塞
      std::cerr << "[warn] 方向分类模型加载失败,忽略: " << e2 << std::endl;
      g_cls = nullptr;
    }
  }

  if (!p.dict_file.empty()) {
    std::ifstream f(p.dict_file.c_str());
    if (!f) {
      err = "字典文件打不开: " + p.dict_file;
      return false;
    }
    std::string line;
    while (std::getline(f, line)) {
      while (!line.empty() && line[line.size() - 1] == '\r')
        line.erase(line.size() - 1);
      g_dict.push_back(line);  // 空行也占位,保证索引对齐
    }
  } else if (!LoadDictFromModel(g_rec, err)) {
    return false;
  }
  if (g_dict.empty()) {
    err = "识别字典为空(没有字典 txt,且模型元数据里也没有内嵌字典)";
    return false;
  }

  g_ready = true;
  return true;
}

bool PaddleOcrReady() { return g_ready; }

std::string PaddleOcrRun(const std::vector<unsigned char>& bytes,
                         std::string& err, std::string* stats,
                         std::vector<OcrLine>* lines) {
  std::lock_guard<std::mutex> lock(g_mutex);
  err.clear();
  if (stats) stats->clear();
  if (lines) lines->clear();
  if (!g_ready) {
    err = "OCR 未初始化";
    return "";
  }

  // 输入字节指纹:用来确认"服务器拿到的图"和"本地复现用的图"是不是同一份
  unsigned long long hash64 = 1469598103934665603ULL;
  for (size_t i = 0; i < bytes.size(); ++i) {
    hash64 ^= (unsigned long long)bytes[i];
    hash64 *= 1099511628211ULL;
  }
  char hashbuf[40];
  snprintf(hashbuf, sizeof(hashbuf), " hash=%016llx", hash64);

  cv::Mat img = cv::imdecode(
      cv::Mat(1, (int)bytes.size(), CV_8UC1, (void*)bytes.data()),
      kImreadColor);

  // GIF 兜底:部分发行版(Rocky/CentOS 的 opencv-imgcodecs)编译时关掉了 GIF,
  // cv::imdecode 对 GIF89a 只会返回空。这里用自带解码器取第一帧。
  bool decoded_gif = false;
  if (img.empty() && SniffFormat(bytes) == "gif") {
    GifFrame gf;
    std::string gerr;
    if (GifDecodeFirstFrame(bytes.empty() ? NULL : bytes.data(), bytes.size(),
                            gf, gerr)) {
      // RGB → BGR(手工换通道,避免依赖各版本 OpenCV 的颜色常量)
      img.create(gf.height, gf.width, CV_8UC3);
      const size_t npix = (size_t)gf.width * (size_t)gf.height;
      unsigned char* dst = img.data;
      const unsigned char* src = &gf.rgb[0];
      for (size_t i = 0; i < npix; ++i) {
        dst[i * 3 + 0] = src[i * 3 + 2];
        dst[i * 3 + 1] = src[i * 3 + 1];
        dst[i * 3 + 2] = src[i * 3 + 0];
      }
      decoded_gif = true;
    } else {
      err = "GIF 解码失败: " + gerr + " 大小=" + std::to_string(bytes.size()) +
            "B 头部=" + HexHead(bytes, 8);
      return "";
    }
  }

  if (img.empty()) {
    // 这里只可能是「解不开」:要么字节根本不是图片(链接过期返回网页等),
    // 要么是当前 OpenCV 没编译该解码器(webp/gif/heic),把线索打全便于排查
    err = "图片解码失败: 格式=" + SniffFormat(bytes) + " 大小=" +
          std::to_string(bytes.size()) + "B 头部=" + HexHead(bytes, 8);
    return "";
  }

  // kImreadColor(IMREAD_COLOR)保证输出 3 通道 BGR,下面按 3 通道处理
  if (img.channels() != 3) {
    err = "图片解码异常: 通道数=" + std::to_string(img.channels());
    return "";
  }

  // 小图(表情包、缩略图)先放大:DB 检测在几十像素的图上基本检测不到文字
  const int kDetMinSide = 320;
  const double kDetMaxUpscale = 6.0;
  cv::Mat work = img;
  int mx = std::max(img.rows, img.cols);
  if (mx > 0 && mx < kDetMinSide) {
    double f = std::min(kDetMaxUpscale, (double)kDetMinSide / (double)mx);
    if (f > 1.0) {
      cv::resize(img, work, cv::Size(), f, f, cv::INTER_CUBIC);
    }
  }

  // --upscale=N:小图(最长边不到 960)再放大一截。字太小、白字压在高光上、
  // 名字条被描边切成几截这类图,给检测器更多像素往往才能把行检全;默认 1.5,
  // 大图(手机长截图等)不放大,保持原速度和原行为。--upscale=1 可关掉。
  if (g_upscale > 1.0f) {
    int mx2 = std::max(work.rows, work.cols);
    if (mx2 > 0 && mx2 < 960 && mx2 < g_det_limit) {
      double f = (double)g_upscale;
      double cap = (double)g_det_limit / (double)mx2;
      if (f > cap) f = cap;
      if (f > 1.0) cv::resize(work, work, cv::Size(), f, f, cv::INTER_CUBIC);
    }
  }

  // det
  cv::Mat det_in;
  DetPreprocess(work, det_in);
  const float dmean[3] = {0.485f, 0.456f, 0.406f};
  const float dstd[3] = {0.229f, 0.224f, 0.225f};
  std::vector<float> input;
  NormalizeChw(det_in, dmean, dstd, input);

  std::vector<float> prob;
  std::vector<int64_t> pshape;
  std::vector<int64_t> ishape;
  ishape.push_back(1);
  ishape.push_back(3);
  ishape.push_back(det_in.rows);
  ishape.push_back(det_in.cols);
  if (!RunSession(g_det, g_det_in, input, ishape, g_det_out, prob, pshape, err))
    return "";
  if (pshape.size() != 4 || prob.empty()) {
    err = "det 输出维度异常";
    return "";
  }

  std::vector<cv::Mat> crops;
  std::vector<cv::Rect> rects;
  int merged = 0;
  DetPost(work, prob.data(), (int)pshape[2], (int)pshape[3], crops,
          lines ? &rects : NULL, &merged);
  if (crops.empty()) {
    if (stats) {
      stats->assign("size=");
      *stats += std::to_string(img.cols);
      *stats += "x";
      *stats += std::to_string(img.rows);
      if (decoded_gif) *stats += "(gif首帧)";
      *stats += hashbuf;
      *stats += " boxes=0";
    }
    return "";  // 没检测到文字 → 空
  }

  // cls + rec;所有文本块合并为一行(空行丢弃、块间用空格分隔),不返回换行符
  std::string text;
  double score_sum = 0.0;
  int kept = 0;
  for (size_t i = 0; i < crops.size(); ++i) {
    const cv::Mat& crop = crops[i];
    // 竖排的框(高 > 1.5 宽)三个候选择优:原样 / 顺时针 90 / 逆时针 90。
    // 之前固定转一个方向,另一种排版的竖排文字必然读成乱码
    const bool tall = crop.rows > crop.cols * 1.5f;
    const int tries = tall ? 3 : 1;
    std::string best_text;
    float best_score = -1.0f;
    for (int k = 0; k < tries; ++k) {
      cv::Mat cand;
      if (k == 0) {
        cand = crop;
      } else {
        cv::transpose(crop, cand);
        cv::flip(cand, cand, k == 1 ? 1 : 0);  // k=1 顺时针 90,k=2 逆时针 90
      }
      if (ClsIsUpsideDown(cand)) cv::flip(cand, cand, -1);
      float sc = 0.0f;
      std::string one = RecLine(cand, err, &sc);
      if (!err.empty()) return "";
      if (sc > best_score) {
        best_score = sc;
        best_text = one;
      }
    }
    if (best_score < g_min_score) continue;  // 置信度过低,当噪声丢弃
    size_t b = best_text.find_first_not_of(" \t");
    if (b == std::string::npos) continue;
    size_t e = best_text.find_last_not_of(" \t");
    if (!text.empty()) text += " ";
    text.append(best_text, b, e - b + 1);
    score_sum += best_score;
    ++kept;
    if (lines && i < rects.size()) {
      OcrLine ol;
      ol.x = rects[i].x;
      ol.y = rects[i].y;
      ol.w = rects[i].width;
      ol.h = rects[i].height;
      ol.score = best_score;
      ol.text = best_text.substr(b, e - b + 1);
      lines->push_back(ol);
    }
  }

  if (stats) {
    *stats = "size=" + std::to_string(img.cols) + "x" + std::to_string(img.rows);
    if (decoded_gif) *stats += "(gif首帧)";
    if (work.cols != img.cols) {
      *stats += "(放大" + std::to_string(work.cols) + "x" +
                std::to_string(work.rows) + ")";
    }
    *stats += hashbuf;
    *stats += " boxes=" + std::to_string(crops.size());
    if (merged > 0) *stats += " merge=" + std::to_string(merged);
    *stats += " kept=" + std::to_string(kept);
    char buf[32];
    snprintf(buf, sizeof(buf), " avg=%.2f", kept ? score_sum / kept : 0.0);
    *stats += buf;
  }
  return text;
}

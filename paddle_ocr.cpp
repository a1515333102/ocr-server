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
  ort->SetIntraOpNumThreads(opt, 4);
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

// 按四点透视裁剪出文本行;竖排(h > 1.5w)旋转为横向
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
  if (H > W * 1.5f) {
    cv::Mat t;
    cv::transpose(crop, t);
    cv::flip(t, crop, 0);
  }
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
static void DetPost(const cv::Mat& img, const float* prob, int H, int W,
                    std::vector<cv::Mat>& crops) {
  cv::Mat pmap(H, W, CV_32F, (void*)prob);
  cv::Mat bin, bin8;
  cv::threshold(pmap, bin, kDetThresh, 1.0, cv::THRESH_BINARY);
  bin.convertTo(bin8, CV_8U, 255.0);

  std::vector<std::vector<cv::Point> > contours;
  cv::findContours(bin8, contours, kFindContoursMode, kFindContoursMethod);

  std::vector<std::pair<cv::Point2f, cv::Mat> > lines;  // (左上角点, 裁剪图)
  for (size_t i = 0; i < contours.size(); ++i) {
    const std::vector<cv::Point>& c = contours[i];
    if (c.size() < 4) continue;
    if (cv::contourArea(c) < 6.0) continue;

    cv::RotatedRect rrect = cv::minAreaRect(c);
    cv::Point2f rp[4];
    rrect.points(rp);
    if (BoxScore(pmap, rp) < kBoxThresh) continue;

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
    OrderPoints(bp);

    cv::Mat crop = WarpCrop(img, bp);
    if (!crop.empty()) lines.push_back(std::make_pair(bp[0], crop));
  }

  // 按阅读顺序排(先上后下,同行的先左后右)
  std::sort(lines.begin(), lines.end(),
            [](const std::pair<cv::Point2f, cv::Mat>& a,
               const std::pair<cv::Point2f, cv::Mat>& b) {
              if (std::fabs(a.first.y - b.first.y) > 10.0f)
                return a.first.y < b.first.y;
              return a.first.x < b.first.x;
            });
  crops.clear();
  for (size_t i = 0; i < lines.size(); ++i) crops.push_back(lines[i].second);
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

static std::string RecLine(const cv::Mat& crop, std::string& err) {
  double ratio = (double)crop.cols / (double)crop.rows;
  int rw = (int)std::ceil(kRecH * ratio);
  if (rw < kRecMinW) rw = kRecMinW;
  if (rw > kRecMaxW) rw = kRecMaxW;

  cv::Mat resized;
  cv::resize(crop, resized, cv::Size(rw, kRecH), 0, 0, cv::INTER_LINEAR);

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
  return CtcDecode(out.data(), (int)oshape[1], (int)oshape[2]);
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

}  // namespace

// ---------------- 对外接口 ----------------

bool PaddleOcrInit(const OcrParams& p, std::string& err) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_ready) return true;

  g_det_limit = p.det_limit_side;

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
                         std::string& err) {
  std::lock_guard<std::mutex> lock(g_mutex);
  err.clear();
  if (!g_ready) {
    err = "OCR 未初始化";
    return "";
  }

  cv::Mat img = cv::imdecode(
      cv::Mat(1, (int)bytes.size(), CV_8UC1, (void*)bytes.data()),
      kImreadColor);
  if (img.empty()) {
    err = "图片解析失败(支持 jpg/png/bmp/webp 等常见格式)";
    return "";
  }

  // det
  cv::Mat det_in;
  DetPreprocess(img, det_in);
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
  DetPost(img, prob.data(), (int)pshape[2], (int)pshape[3], crops);
  if (crops.empty()) return "";  // 没检测到文字 → 空

  // cls + rec;所有文本块合并为一行(空行丢弃、块间用空格分隔),不返回换行符
  std::string text;
  for (size_t i = 0; i < crops.size(); ++i) {
    if (ClsIsUpsideDown(crops[i])) cv::flip(crops[i], crops[i], -1);
    std::string one = RecLine(crops[i], err);
    if (!err.empty()) return "";
    size_t b = one.find_first_not_of(" \t");
    if (b == std::string::npos) continue;
    size_t e = one.find_last_not_of(" \t");
    if (!text.empty()) text += " ";
    text.append(one, b, e - b + 1);
  }
  return text;
}

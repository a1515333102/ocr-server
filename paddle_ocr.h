// paddle_ocr.h — PaddleOCR(PP-OCRv4)ONNX 推理引擎接口
#pragma once
#include <string>
#include <vector>

struct OcrParams {
  std::string det_model;       // 文本检测模型 onnx(如 ch_PP-OCRv4_det_infer.onnx)
  std::string cls_model;       // 方向分类模型 onnx(可留空,跳过方向矫正)
  std::string rec_model;       // 文本识别模型 onnx(如 ch_PP-OCRv4_rec_infer.onnx)
  std::string dict_file;       // 识别字典 ppocr_keys_v1.txt
  int det_limit_side = 1288;   // 检测前图片最长边缩放上限(越大越准越慢;1288 对小字表格更友好)
  float min_score = 0.0f;      // 文本行置信度下限,低于它的结果丢弃(0 = 全保留)
  float upscale = 1.5f;        // 小图(最长边<960)放大倍数,默认 1.5;1 = 不放大
  bool det_dump = false;       // 把检测阶段的候选框(面积/置信度/采用或丢弃原因)打到 stderr
  int threads = 4;             // onnxruntime 单图内并行线程数(server 大模型建议设成核数)
};

// 初始化(加载模型 + 字典),失败返回 false 并填 err
bool PaddleOcrInit(const OcrParams& p, std::string& err);

// 单行结果(调试用:可看出哪个框出问题、置信度多少)
struct OcrLine {
  int x = 0, y = 0, w = 0, h = 0;  // 原图坐标下的外接矩形
  float score = 0.0f;              // 识别置信度
  std::string text;
};

// 识别一张图片(任意常见格式字节);所有文本块按阅读顺序用空格合并为一行的 UTF-8 文本
// stats 非空时写入本次诊断信息(原图尺寸/是否放大/检测到的文本框数),便于排查空结果
// lines 非空时逐行写入框坐标/置信度/文本
std::string PaddleOcrRun(const std::vector<unsigned char>& img_bytes,
                         std::string& err, std::string* stats = nullptr,
                         std::vector<OcrLine>* lines = nullptr);

bool PaddleOcrReady();

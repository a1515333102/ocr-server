// ============================================================
// 极简 GIF 解码器(只取第一帧),零依赖、不依赖 OpenCV
//
// 为什么需要它:Rocky/CentOS 系发行版自带的 opencv-imgcodecs 在编译时把
// GIF 解码器关掉了(cv::imdecode 对 GIF89a 直接返回空),于是动图表情包
// 一律解码失败。这里自己按 GIF89a 规范解第一帧,输出 RGB24,交给调用方
// 转成 cv::Mat,不引入任何新依赖,也不用重编 OpenCV。
//
// 支持:全局/局部调色板、透明色、交错(interlace)、多帧(只取第一帧)。
// ============================================================
#ifndef GIF_DECODE_H_
#define GIF_DECODE_H_

#include <cstddef>
#include <string>
#include <vector>

struct GifFrame {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> rgb;  // RGB24,长度 = width*height*3
};

// 成功返回 true 并填 out;失败返回 false,err 写明原因(中文,直接进日志)
bool GifDecodeFirstFrame(const unsigned char* data, size_t len, GifFrame& out,
                         std::string& err);

#endif  // GIF_DECODE_H_

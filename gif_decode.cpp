#include "gif_decode.h"

#include <cstdio>
#include <cstring>

namespace {

// 单帧像素上限,防止畸形/恶意图把内存吃穿(4000 万像素 ≈ 120MB RGB)
const size_t kMaxPixels = 40u * 1000u * 1000u;

class Reader {
 public:
  Reader(const unsigned char* d, size_t n) : d_(d), n_(n) {}

  bool ok() const { return ok_; }
  size_t pos() const { return i_; }

  bool Need(size_t k) {
    if (!ok_) return false;
    if (i_ + k > n_) {
      ok_ = false;
      return false;
    }
    return true;
  }

  int U8() {
    if (!Need(1)) return 0;
    return (int)d_[i_++];
  }

  int U16() {
    if (!Need(2)) return 0;
    int v = (int)d_[i_] | ((int)d_[i_ + 1] << 8);
    i_ += 2;
    return v;
  }

  bool Take(size_t k, std::vector<unsigned char>& out) {
    if (!Need(k)) return false;
    out.assign(d_ + i_, d_ + i_ + k);
    i_ += k;
    return true;
  }

  // GIF 数据子块:每块 1 字节长度 + 数据,0 长度表示结束
  bool ReadSubBlocks(std::vector<unsigned char>& out) {
    for (;;) {
      int n = U8();
      if (!ok_) return false;
      if (n == 0) return true;
      if (!Need((size_t)n)) return false;
      out.insert(out.end(), d_ + i_, d_ + i_ + (size_t)n);
      i_ += (size_t)n;
    }
  }

  bool SkipSubBlocks() {
    for (;;) {
      int n = U8();
      if (!ok_) return false;
      if (n == 0) return true;
      if (!Need((size_t)n)) return false;
      i_ += (size_t)n;
    }
  }

 private:
  const unsigned char* d_;
  size_t n_;
  size_t i_ = 0;
  bool ok_ = true;
};

// GIF 的 LZW 码流是"低位在前"逐位拼接的,且跨子块连续
class BitReader {
 public:
  BitReader(const unsigned char* d, size_t n) : d_(d), n_(n) {}

  bool Get(int nbits, int& v) {
    if (!d_ || bit_ + (size_t)nbits > n_ * 8) return false;
    int out = 0;
    for (int k = 0; k < nbits; ++k) {
      size_t b = bit_ + (size_t)k;
      out |= ((d_[b >> 3] >> (b & 7)) & 1) << k;
    }
    bit_ += (size_t)nbits;
    v = out;
    return true;
  }

 private:
  const unsigned char* d_;
  size_t n_;
  size_t bit_ = 0;
};

// 标准 GIF LZW 解码。want = 本帧应有的索引个数,解够就停(首帧足够)
bool LzwDecode(const std::vector<unsigned char>& in, int min_code, size_t want,
               std::vector<unsigned char>& out, std::string& err) {
  if (min_code < 2 || min_code > 8) {
    err = "LZW 最小码长非法";
    return false;
  }
  const int clear = 1 << min_code;
  const int eoi = clear + 1;

  std::vector<int> prefix(4096, 0);
  std::vector<unsigned char> suffix(4096, 0);
  for (int i = 0; i < clear; ++i) suffix[i] = (unsigned char)i;

  int next = eoi + 1;
  int code_size = min_code + 1;
  int old = -1;
  int first = 0;

  BitReader br(in.empty() ? NULL : &in[0], in.size());
  std::vector<int> stack;
  stack.reserve(4096);

  out.clear();
  out.reserve(want);

  for (;;) {
    int code = 0;
    if (!br.Get(code_size, code)) break;  // 数据提前结束:用已解出的部分
    if (code == clear) {
      next = eoi + 1;
      code_size = min_code + 1;
      old = -1;
      continue;
    }
    if (code == eoi) break;

    const int in_code = code;
    stack.clear();
    if (code >= next) {
      // KwKwK:码还没进字典,内容是"上一条 + 上一条首字符"
      if (old < 0) {
        err = "LZW 首码越界";
        return false;
      }
      stack.push_back(first);
      code = old;
    }
    while (code >= clear) {
      if (code >= next || stack.size() > 4096) {
        err = "LZW 码表引用越界";
        return false;
      }
      stack.push_back(suffix[code]);
      code = prefix[code];
    }
    first = code;
    stack.push_back(code);

    for (size_t k = stack.size(); k-- > 0;) {
      out.push_back(suffix[stack[k]]);
      if (out.size() >= want) break;
    }

    if (old >= 0 && next < 4096) {
      prefix[next] = old;
      suffix[next] = (unsigned char)first;
      ++next;
      if (next == (1 << code_size) && code_size < 12) ++code_size;
    }
    old = in_code;
    if (out.size() >= want) break;
  }

  if (out.size() < want) out.resize(want, 0);  // 数据不足,剩余按 0 填充
  return true;
}

}  // namespace

bool GifDecodeFirstFrame(const unsigned char* data, size_t len, GifFrame& out,
                         std::string& err) {
  err.clear();
  out.width = 0;
  out.height = 0;
  out.rgb.clear();

  if (!data || len < 13) {
    err = "GIF 数据太短";
    return false;
  }

  Reader r(data, len);

  std::vector<unsigned char> hdr;
  if (!r.Take(6, hdr) ||
      (memcmp(&hdr[0], "GIF87a", 6) != 0 && memcmp(&hdr[0], "GIF89a", 6) != 0)) {
    err = "不是 GIF87a/GIF89a";
    return false;
  }

  const int w = r.U16();
  const int h = r.U16();
  const int packed = r.U8();
  const int bg_index = r.U8();  // 背景色索引:画布固定白底,这个值用不到
  (void)bg_index;
  r.U8();  // 像素宽高比,忽略

  if (!r.ok() || w <= 0 || h <= 0) {
    err = "GIF 逻辑屏幕尺寸非法";
    return false;
  }
  if ((size_t)w * (size_t)h > kMaxPixels) {
    err = "GIF 尺寸过大(" + std::to_string(w) + "x" + std::to_string(h) + ")";
    return false;
  }

  std::vector<unsigned char> gct;
  if (packed & 0x80) {
    size_t n = 3u * (size_t)(2 << (packed & 7));
    if (!r.Take(n, gct)) {
      err = "GIF 全局调色板不完整";
      return false;
    }
  }

  // 画布固定白底:透明区域(以及小于逻辑屏的帧留出的边)填白,
  // 比按背景色调色板填色对 OCR 友好,也和浏览器"透明=透出白页"的观感一致
  std::vector<unsigned char> canvas((size_t)w * (size_t)h * 3, 0xFF);

  int transparent = -1;  // -1 = 本帧没有透明色

  for (;;) {
    const int intro = r.U8();
    if (!r.ok()) {
      err = "GIF 在图像帧之前就结束了";
      return false;
    }
    if (intro == 0x3B) {  // trailer
      err = "GIF 里没有图像帧";
      return false;
    }

    if (intro == 0x21) {  // 扩展块
      const int label = r.U8();
      if (label == 0xF9) {  // 图形控制:透明色/延迟
        const int size = r.U8();
        if (!r.ok()) {
          err = "GIF 图形控制块不完整";
          return false;
        }
        int flags = 0, tindex = 0;
        if (size >= 4) {
          flags = r.U8();
          r.U16();  // 延迟时间,用不到
          tindex = r.U8();
          for (int k = 4; k < size; ++k) r.U8();
        } else {
          for (int k = 0; k < size; ++k) r.U8();
        }
        r.U8();  // 块结束符
        if (!r.ok()) {
          err = "GIF 图形控制块不完整";
          return false;
        }
        transparent = (flags & 0x01) ? tindex : -1;
      } else {
        if (!r.SkipSubBlocks()) {
          err = "GIF 扩展块不完整";
          return false;
        }
      }
      continue;
    }

    if (intro != 0x2C) {  // 只可能是图像描述符
      char buf[48];
      snprintf(buf, sizeof(buf), "GIF 块标识异常(0x%02X)", intro);
      err = buf;
      return false;
    }

    // ---- 图像描述符 ----
    const int fx = r.U16();
    const int fy = r.U16();
    const int fw = r.U16();
    const int fh = r.U16();
    const int ip = r.U8();
    if (!r.ok() || fw <= 0 || fh <= 0) {
      err = "GIF 图像尺寸非法";
      return false;
    }
    if ((size_t)fw * (size_t)fh > kMaxPixels) {
      err = "GIF 图像尺寸过大";
      return false;
    }

    std::vector<unsigned char> lct;
    const std::vector<unsigned char>* pal = &gct;
    if (ip & 0x80) {
      size_t n = 3u * (size_t)(2 << (ip & 7));
      if (!r.Take(n, lct)) {
        err = "GIF 局部调色板不完整";
        return false;
      }
      pal = &lct;
    }
    const int pal_n = (int)(pal->size() / 3);

    const int min_code = r.U8();
    std::vector<unsigned char> lzw;
    if (!r.ok() || !r.ReadSubBlocks(lzw)) {
      err = "GIF 图像数据不完整";
      return false;
    }

    std::vector<unsigned char> idx;
    if (!LzwDecode(lzw, min_code, (size_t)fw * (size_t)fh, idx, err)) return false;

    // 交错存储:按 4 趟(0/8、4/8、2/4、1/2)还原行序
    std::vector<int> row_map((size_t)fh);
    if (ip & 0x40) {
      static const int kStart[4] = {0, 4, 2, 1};
      static const int kStep[4] = {8, 8, 4, 2};
      int row = 0;
      for (int pass = 0; pass < 4; ++pass) {
        for (int y = kStart[pass]; y < fh; y += kStep[pass]) {
          if (row < fh) row_map[(size_t)row++] = y;
        }
      }
      while (row < fh) row_map[(size_t)row] = row++;
    } else {
      for (int y = 0; y < fh; ++y) row_map[(size_t)y] = y;
    }

    for (int sy = 0; sy < fh; ++sy) {
      const size_t src = (size_t)sy * (size_t)fw;
      if (src + (size_t)fw > idx.size()) break;
      const int dy = fy + row_map[(size_t)sy];
      if (dy < 0 || dy >= h) continue;
      unsigned char* dst = &canvas[((size_t)dy * (size_t)w) * 3];
      for (int sx = 0; sx < fw; ++sx) {
        const int dx = fx + sx;
        if (dx < 0 || dx >= w) continue;
        const int ci = (int)idx[src + (size_t)sx];
        if (ci == transparent) continue;  // 透明像素保留画布底色
        if (ci < pal_n) {
          const unsigned char* c = &(*pal)[(size_t)ci * 3];
          dst[(size_t)dx * 3 + 0] = c[0];
          dst[(size_t)dx * 3 + 1] = c[1];
          dst[(size_t)dx * 3 + 2] = c[2];
        }
      }
    }

    out.width = w;
    out.height = h;
    out.rgb.swap(canvas);
    return true;
  }
}

// ============================================================
// OCR 图片文字识别 HTTP 服务(PaddleOCR PP-OCRv4 + onnxruntime)
//
// 接口:
//   POST /ocr   body: {"url": "https://xxx/a.jpg"}
//   POST /      不带路径直接 POST 根路径也可以,body 同上
//   GET  /ocr?url=https://xxx/a.jpg
//   GET  /ping
//
// 返回(text/plain,直接返回文字本身):
//   成功: 识别出的文字,没识别到内容则返回空 body
//   失败: HTTP 400/500,body 为错误原因
//
// 编译(见 build.sh):
//   g++ -std=c++11 -O2 -pthread main.cpp paddle_ocr.cpp -Iinclude -Llib -lonnxruntime -lcurl
//   加上 pkg-config 的 OpenCV 头文件与库(opencv / opencv3 / opencv4 任一)
//
// 运行前先执行 ort_fetch.sh 和 models_fetch.sh 下载运行库与模型
// ============================================================

#include <arpa/inet.h>
#include <netinet/in.h>
#include <dirent.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <curl/curl.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "paddle_ocr.h"

// ---------------- 配置 ----------------
static const size_t kMaxImageBytes = 20 * 1024 * 1024;  // 图片大小上限 20MB
static const size_t kMaxBodyBytes  = 2 * 1024 * 1024;   // 请求 body 上限 2MB
static bool g_verify_ssl = false;  // 下载图片时是否校验 https 证书

static std::atomic<int> g_active(0);  // 当前并发连接数
static OcrParams g_params;
static std::string g_models_dir = "models";  // 模型扫描目录(--model=server 时指向 models/server)

// ---------------- 日志 ----------------
static void LogLine(const std::string& s) {
  std::time_t t = std::time(nullptr);
  struct tm tmv;
  localtime_r(&t, &tmv);
  char ts[32];
  strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tmv);
  std::cout << "[" << ts << "] " << s << "\n";
  std::cout.flush();
}

// ---------------- 极简 JSON 工具 ----------------
// 只做一件事:从 JSON 对象里提取顶层字符串字段 "url"(容错解析)

static void Utf8Append(std::string& out, unsigned cp) {
  if (cp < 0x80) {
    out += (char)cp;
  } else if (cp < 0x800) {
    out += (char)(0xC0 | (cp >> 6));
    out += (char)(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += (char)(0xE0 | (cp >> 12));
    out += (char)(0x80 | ((cp >> 6) & 0x3F));
    out += (char)(0x80 | (cp & 0x3F));
  } else {
    out += (char)(0xF0 | (cp >> 18));
    out += (char)(0x80 | ((cp >> 12) & 0x3F));
    out += (char)(0x80 | ((cp >> 6) & 0x3F));
    out += (char)(0x80 | (cp & 0x3F));
  }
}

static void JsonSkipWs(const std::string& s, size_t& i) {
  while (i < s.size() &&
         (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n'))
    ++i;
}

static bool JsonGetStringField(const std::string& s, const char* key,
                               std::string& out) {
  std::string pat = "\"" + std::string(key) + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return false;
  p += pat.size();
  JsonSkipWs(s, p);
  if (p >= s.size() || s[p] != ':') return false;
  ++p;
  JsonSkipWs(s, p);
  if (p >= s.size() || s[p] != '"') return false;
  ++p;
  out.clear();
  while (p < s.size()) {
    char c = s[p++];
    if (c == '"') return true;
    if (c != '\\') {
      out += c;
      continue;
    }
    if (p >= s.size()) return false;
    char e = s[p++];
    switch (e) {
      case '"':  out += '"';  break;
      case '\\': out += '\\'; break;
      case '/':  out += '/';  break;
      case 'b':  out += '\b'; break;
      case 'f':  out += '\f'; break;
      case 'n':  out += '\n'; break;
      case 'r':  out += '\r'; break;
      case 't':  out += '\t'; break;
      case 'u': {
        if (p + 4 > s.size()) return false;
        unsigned cp = (unsigned)strtoul(s.substr(p, 4).c_str(), nullptr, 16);
        p += 4;
        if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() &&
            s[p] == '\\' && s[p + 1] == 'u') {
          unsigned lo = (unsigned)strtoul(s.substr(p + 2, 4).c_str(), nullptr, 16);
          if (lo >= 0xDC00 && lo <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            p += 6;
          }
        }
        Utf8Append(out, cp);
        break;
      }
      default: return false;
    }
  }
  return false;
}

// ---------------- 下载图片(libcurl) ----------------
static size_t CurlWrite(char* p, size_t sz, size_t n, void* ud) {
  auto* out = static_cast<std::vector<unsigned char>*>(ud);
  size_t total = sz * n;
  if (out->size() + total > kMaxImageBytes) return 0;  // 超限,中断下载
  out->insert(out->end(), p, p + total);
  return total;
}

// 下载结果的特征描述:失败时用来判断是「格式不支持」还是「拿到的根本不是图片」
// (QQ/微信 CDN 链接过期后常返回 200 + 一段错误页,光看"解码失败"没法排查)
static std::string DescribeBytes(const std::vector<unsigned char>& b,
                                const std::string& ctype) {
  std::string s = "content-type=" + (ctype.empty() ? std::string("(无)") : ctype);
  s += " 大小=" + std::to_string(b.size()) + "B";
  if (b.empty()) {
    s += " 内容为空";
    return s;
  }
  const unsigned char* p = b.data();
  size_t n = b.size();
  std::string kind = "未知";
  if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF) kind = "jpeg";
  else if (n >= 8 && p[0] == 0x89 && p[1] == 'P' && p[2] == 'N' && p[3] == 'G')
    kind = "png";
  else if (n >= 3 && p[0] == 'G' && p[1] == 'I' && p[2] == 'F') kind = "gif";
  else if (n >= 2 && p[0] == 'B' && p[1] == 'M') kind = "bmp";
  else if (n >= 12 && memcmp(p, "RIFF", 4) == 0 && memcmp(p + 8, "WEBP", 4) == 0)
    kind = "webp";
  else if (n >= 12 && memcmp(p + 4, "ftyp", 4) == 0) {
    std::string brand((const char*)p + 8, 4);
    for (size_t i = 0; i < brand.size(); ++i)
      if (brand[i] < 0x20 || brand[i] > 0x7E) brand[i] = '?';
    kind = "heif/avif(ftyp=" + brand + ")";
  } else if (p[0] == '<') {
    kind = "html/xml(不是图片)";
  } else if (p[0] == '{' || p[0] == '[') {
    kind = "json(不是图片)";
  }
  s += " 格式=" + kind;

  static const char* kHex = "0123456789abcdef";
  std::string head;
  for (size_t i = 0; i < n && i < 8; ++i) {
    if (!head.empty()) head += ' ';
    head += kHex[p[i] >> 4];
    head += kHex[p[i] & 0x0F];
  }
  s += " 头部=" + head;
  return s;
}

static bool DownloadImage(const std::string& url,
                          std::vector<unsigned char>& out, std::string& err,
                          std::string* ctype = nullptr) {
  CURL* c = curl_easy_init();
  if (!c) {
    err = "curl 初始化失败";
    return false;
  }
  char ebuf[CURL_ERROR_SIZE];
  ebuf[0] = 0;
  curl_easy_setopt(c, CURLOPT_URL, url.c_str());
  curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(c, CURLOPT_MAXREDIRS, 8L);
  curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(c, CURLOPT_TIMEOUT, 30L);
  curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(c, CURLOPT_USERAGENT, "Mozilla/5.0 (ocr-server/1.0)");
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, CurlWrite);
  curl_easy_setopt(c, CURLOPT_WRITEDATA, &out);
  curl_easy_setopt(c, CURLOPT_ERRORBUFFER, ebuf);
  curl_easy_setopt(c, CURLOPT_SSL_VERIFYPEER, g_verify_ssl ? 1L : 0L);
  curl_easy_setopt(c, CURLOPT_SSL_VERIFYHOST, g_verify_ssl ? 2L : 0L);

  CURLcode rc = curl_easy_perform(c);
  long http_code = 0;
  curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &http_code);
  char* ct = nullptr;
  curl_easy_getinfo(c, CURLINFO_CONTENT_TYPE, &ct);
  // ct 指向 libcurl 内部缓冲,cleanup 后失效,先拷出来
  if (ctype) *ctype = (ct ? ct : "");
  curl_easy_cleanup(c);

  if (rc != CURLE_OK) {
    err = std::string("图片下载失败: ") +
          (ebuf[0] ? ebuf : curl_easy_strerror(rc));
    return false;
  }
  if (http_code != 200) {
    err = "图片地址返回 HTTP " + std::to_string(http_code);
    return false;
  }
  if (out.empty()) {
    err = "图片内容为空";
    return false;
  }
  return true;
}

// ---------------- HTTP 服务 ----------------

static int HexVal(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static std::string UrlDecode(const std::string& s) {
  std::string r;
  r.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      int h = HexVal(s[i + 1]), l = HexVal(s[i + 2]);
      if (h >= 0 && l >= 0) {
        r.push_back((char)(h * 16 + l));
        i += 2;
        continue;
      }
    }
    r.push_back(s[i] == '+' ? ' ' : s[i]);
  }
  return r;
}

static std::string QueryParam(const std::string& query, const std::string& key) {
  size_t p = 0;
  while (p <= query.size()) {
    size_t amp = query.find('&', p);
    std::string kv = query.substr(p, amp == std::string::npos
                                         ? std::string::npos
                                         : amp - p);
    size_t eq = kv.find('=');
    std::string k = (eq == std::string::npos) ? kv : kv.substr(0, eq);
    if (k == key)
      return UrlDecode(eq == std::string::npos ? "" : kv.substr(eq + 1));
    if (amp == std::string::npos) break;
    p = amp + 1;
  }
  return "";
}

static bool DecodeChunked(const std::string& in, std::string& out) {
  out.clear();
  size_t p = 0;
  while (true) {
    size_t eol = in.find("\r\n", p);
    if (eol == std::string::npos) return false;
    unsigned long n = strtoul(in.substr(p, eol - p).c_str(), nullptr, 16);
    p = eol + 2;
    if (n == 0) return true;  // 结束块,忽略后面的 trailer
    if (p + n > in.size()) return false;
    out.append(in, p, n);
    p += n;
    if (in.compare(p, 2, "\r\n") != 0) return false;
    p += 2;
  }
}

static bool ReadRequest(int fd, std::string& method, std::string& path,
                        std::string& query, std::string& body) {
  std::string raw;
  char buf[4096];
  size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    if (raw.size() > 64 * 1024) return false;
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) return false;
    raw.append(buf, (size_t)n);
    header_end = raw.find("\r\n\r\n");
  }

  std::string head = raw.substr(0, header_end);
  body = raw.substr(header_end + 4);

  std::string lower;
  lower.reserve(head.size());
  for (size_t i = 0; i < head.size(); ++i) {
    char ch = head[i];
    lower.push_back((ch >= 'A' && ch <= 'Z') ? (char)(ch + 32) : ch);
  }

  size_t l1 = head.find("\r\n");
  std::string reqline = head.substr(0, l1 == std::string::npos ? head.size() : l1);
  size_t sp1 = reqline.find(' ');
  size_t sp2 = reqline.rfind(' ');
  if (sp1 == std::string::npos || sp2 == sp1) return false;
  method = reqline.substr(0, sp1);
  std::string target = reqline.substr(sp1 + 1, sp2 - sp1 - 1);
  size_t q = target.find('?');
  if (q == std::string::npos) {
    path = target;
  } else {
    path = target.substr(0, q);
    query = target.substr(q + 1);
  }

  size_t p = lower.find("\r\ncontent-length:");
  if (p != std::string::npos) {
    size_t vs = head.find_first_not_of(" \t", p + strlen("\r\ncontent-length:"));
    size_t ve = (vs == std::string::npos) ? std::string::npos
                                          : head.find("\r\n", vs);
    if (vs != std::string::npos && ve != std::string::npos) {
      unsigned long long cl =
          strtoull(head.substr(vs, ve - vs).c_str(), nullptr, 10);
      if (cl > kMaxBodyBytes) return false;
      while (body.size() < cl) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        body.append(buf, (size_t)n);
      }
      body.resize(cl);
    }
  } else if (lower.find("transfer-encoding:") != std::string::npos &&
             lower.find("chunked") != std::string::npos) {
    std::string decoded;
    while (!DecodeChunked(body, decoded)) {
      if (body.size() > kMaxBodyBytes) return false;
      ssize_t n = recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) return false;
      body.append(buf, (size_t)n);
    }
    body = decoded;
  }
  return true;
}

static void SendRaw(int fd, int status, const char* ctype,
                    const std::string& body) {
  const char* reason = (status == 200)   ? "OK"
                       : (status == 400) ? "BAD REQUEST"
                       : (status == 404) ? "NOT FOUND"
                                         : "INTERNAL SERVER ERROR";
  std::string out;
  out.reserve(body.size() + 192);
  out += "HTTP/1.1 " + std::to_string(status) + " ";
  out += reason;
  out += "\r\nContent-Type: ";
  out += ctype;
  out += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  out += "Connection: close\r\n";
  out += "Access-Control-Allow-Origin: *\r\n";
  out += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
  out += "Access-Control-Allow-Headers: Content-Type\r\n";
  out += "\r\n";
  out += body;

  size_t off = 0;
  while (off < out.size()) {
    ssize_t n = send(fd, out.data() + off, out.size() - off, 0);
    if (n <= 0) break;
    off += (size_t)n;
  }
}

// 调试响应里的 JSON 转义(识别文本可能含引号/反斜杠/换行)
static std::string JsonEscape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (size_t i = 0; i < s.size(); ++i) {
    unsigned char c = (unsigned char)s[i];
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          snprintf(b, sizeof(b), "\\u%04x", (int)c);
          o += b;
        } else {
          o += (char)c;
        }
    }
  }
  return o;
}

// 请求体里 "debug": 1/true/"1" 都算开(用来返回逐行的框坐标和置信度)
static bool JsonFlagOn(const std::string& body, const char* key) {
  std::string pat = std::string("\"") + key + "\"";
  size_t p = body.find(pat);
  if (p == std::string::npos) return false;
  p = body.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
  if (p >= body.size()) return false;
  char c = body[p];
  if (c == '1' || c == 't' || c == 'T') return true;
  if (c == '"' && p + 1 < body.size()) {
    char d = body[p + 1];
    return d == '1' || d == 't' || d == 'T';
  }
  return false;
}

static void HandleConnection(int fd) {
  std::string method, path, query, body;
  if (!ReadRequest(fd, method, path, query, body)) return;

  if (method == "OPTIONS") {
    SendRaw(fd, 200, "application/json; charset=utf-8", "{\"code\":0}");
    return;
  }

  // 健康检查:GET / 或 GET /ping
  if ((path == "/" || path == "/ping") &&
      (method == "GET" || method == "HEAD")) {
    SendRaw(fd, 200, "application/json; charset=utf-8",
            "{\"code\":0,\"msg\":\"pong\"}");
    return;
  }

  // 识别入口:/ocr;不带路径直接 POST / 也当作识别请求
  const bool is_ocr = (path == "/ocr" || path == "/ocr/") ||
                      (path == "/" && (method == "POST" || method == "PUT"));
  if (is_ocr) {
    auto t0 = std::chrono::steady_clock::now();
    std::string url, errmsg, stats;
    int status = 200;
    bool ok = true;

    if (method == "POST" || method == "PUT") {
      std::string v;
      if (JsonGetStringField(body, "url", v) && !v.empty()) {
        url = v;
      } else {
        ok = false;
        status = 400;
        errmsg = "JSON 中缺少 url 字段,如 {\"url\":\"https://.../a.jpg\"}";
      }
    } else if (method == "GET") {
      url = QueryParam(query, "url");
      if (url.empty()) {
        ok = false;
        status = 400;
        errmsg = "缺少 url 参数,如 /ocr?url=https://.../a.jpg";
      }
    } else {
      ok = false;
      status = 400;
      errmsg = "仅支持 GET/POST";
    }

    std::string text;
    const bool debug = JsonFlagOn(body, "debug");
    std::vector<OcrLine> lines;
    if (ok) {
      std::vector<unsigned char> img;
      std::string ctype;
      if (!DownloadImage(url, img, errmsg, &ctype)) {
        ok = false;
        status = 500;
      } else {
        text = PaddleOcrRun(img, errmsg, &stats, debug ? &lines : NULL);
        if (!errmsg.empty()) {
          ok = false;
          status = 500;
          // 解不开时把下载到的内容特征一起打出来,一眼看出是链接过期还是格式问题
          errmsg += " [" + DescribeBytes(img, ctype) + "]";
        }
      }
    }

    int ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - t0)
                 .count();

    if (ok) {
      LogLine("OCR 成功 ms=" + std::to_string(ms) +
              " text_len=" + std::to_string(text.size()) +
              (stats.empty() ? "" : " " + stats) + " url=" + url +
              " 识别文本: " + text);
      if (debug) {
        // {"code":0,"ms":..,"text":"..","stats":"..","lines":[{x,y,w,h,s,t}..]}
        std::string js = "{\"code\":0,\"ms\":" + std::to_string(ms) +
                         ",\"text\":\"" + JsonEscape(text) +
                         "\",\"stats\":\"" + JsonEscape(stats) + "\",\"lines\":[";
        for (size_t i = 0; i < lines.size(); ++i) {
          if (i) js += ",";
          char sb[32];
          snprintf(sb, sizeof(sb), "%.3f", lines[i].score);
          js += "{\"x\":" + std::to_string(lines[i].x) +
                ",\"y\":" + std::to_string(lines[i].y) +
                ",\"w\":" + std::to_string(lines[i].w) +
                ",\"h\":" + std::to_string(lines[i].h) + ",\"s\":" + sb +
                ",\"t\":\"" + JsonEscape(lines[i].text) + "\"}";
        }
        js += "]}";
        SendRaw(fd, 200, "application/json; charset=utf-8", js);
      } else {
        SendRaw(fd, 200, "text/plain; charset=utf-8", text);
      }
    } else {
      LogLine("OCR 失败(HTTP " + std::to_string(status) + ") " + errmsg +
              " url=" + url);
      SendRaw(fd, status, "text/plain; charset=utf-8", errmsg);
    }
    return;
  }

  SendRaw(fd, 404, "text/plain; charset=utf-8", "not found");
}

// ---------------- 模型路径 ----------------

// 没有显式指定路径时,从模型目录自动扫描(det/rec/cls/字典)
// 目录由 --models=DIR 或 --model=server(等价 models/server)指定,默认 models
static void ScanModelDir(OcrParams& p, const std::string& dir) {
  DIR* d = opendir(dir.c_str());
  if (!d) return;
  struct dirent* e;
  while ((e = readdir(d)) != nullptr) {
    std::string n = e->d_name;
    if (n.size() > 5 && n.find(".onnx") != std::string::npos) {
      if (p.det_model.empty() && n.find("det") != std::string::npos)
        p.det_model = dir + "/" + n;
      else if (p.rec_model.empty() && n.find("rec") != std::string::npos)
        p.rec_model = dir + "/" + n;
      else if (p.cls_model.empty() && n.find("cls") != std::string::npos)
        p.cls_model = dir + "/" + n;
    } else if (p.dict_file.empty() && n.size() > 4 &&
               n.find(".txt") != std::string::npos &&
               (n.find("keys") != std::string::npos ||
                n.find("dict") != std::string::npos)) {
      p.dict_file = dir + "/" + n;  // 只认字典文件,避免误选打包元数据 txt
    }
  }
  closedir(d);
}

static void ResolveDefaultModels(OcrParams& p) {
  if (!p.det_model.empty() && !p.rec_model.empty() && !p.dict_file.empty())
    return;
  DIR* d = opendir(g_models_dir.c_str());
  if (d) {
    closedir(d);
  } else if (g_models_dir != "models") {
    std::cerr << "警告: 模型目录 " << g_models_dir
              << " 不存在,回退 models/(server 版请先执行 bash models_fetch.sh server)\n";
    g_models_dir = "models";
  }
  ScanModelDir(p, g_models_dir);
  // 子目录(如 models/server)里只放了模型时,字典/方向模型回退到父目录 models/
  if (g_models_dir != "models" &&
      (p.dict_file.empty() || p.cls_model.empty()))
    ScanModelDir(p, "models");
}

static void PrintUsage() {
  std::cout
      << "OCR 图片文字识别 HTTP 服务(PaddleOCR PP-OCRv4 + onnxruntime)\n"
      << "\n"
      << "用法: ./ocr-server [端口] [选项]\n"
      << "  ./ocr-server 8080\n"
      << "  ./ocr-server --port=8080 --host=0.0.0.0 --det-side=960\n"
      << "\n"
      << "选项:\n"
      << "  --port=端口        监听端口,默认 8080\n"
      << "  --host=地址        监听地址,默认 0.0.0.0(只用 nginx 反代时建议 127.0.0.1)\n"
      << "  --det=文件         文本检测模型 onnx(默认自动扫描 models/ 目录)\n"
      << "  --rec=文件         文本识别模型 onnx\n"
      << "  --cls=文件         方向分类模型 onnx(可缺省)\n"
      << "  --dict=文件        识别字典 txt(默认扫描 models/*.txt)\n"
      << "  --model=server     用 models/server/ 下的 server 版大模型(更准,单张慢 10 倍以上)\n"
      << "  --models=目录      指定模型扫描目录(默认 models)\n"
      << "  --threads=N        推理线程数,默认 4(server 版建议设成 CPU 核数)\n"
      << "  --det-side=N       检测前最长边缩放上限,默认 1288(越大越准越慢)\n"
      << "  --min-score=0.6    丢弃置信度低于该值的文本行(0-1,默认 0 不过滤)\n"
      << "  --upscale=1.5      小图(最长边<960)放大倍数,默认 1.5;--upscale=1 关闭\n"
      << "  --det-dump         打印检测阶段每个候选框的面积/置信度/丢弃原因(排查漏框)\n"
      << "  --verify-ssl       下载图片时校验 https 证书\n"
      << "  --selftest         自检(加载模型后退出)\n"
      << "  --ocr-file=图片    直接识别本地图片,打印文字后退出(排查/回归测试)\n"
      << "\n"
      << "接口:\n"
      << "  POST /ocr   body: {\"url\":\"https://.../a.jpg\"}\n"
      << "  POST /      不带路径直接 POST 根路径也可以,body 同上\n"
      << "  POST /ocr   body 加 \"debug\":1 时返回 JSON,含每行框坐标/置信度\n"
      << "  GET  /ocr?url=https://.../a.jpg\n"
      << "  GET  /ping\n"
      << "\n"
      << "响应: /ocr 直接返回识别出的文字(text/plain);\n"
      << "      没识别到内容返回空;出错返回 HTTP 400/500 + 错误原因\n";
}

int main(int argc, char** argv) {
  int port = 8080;
  std::string host = "0.0.0.0";
  std::string ocr_file;
  bool selftest = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--port=", 0) == 0) {
      port = atoi(a.c_str() + 7);
    } else if (a.rfind("--host=", 0) == 0) {
      host = a.c_str() + 7;
    } else if (a.rfind("--det=", 0) == 0) {
      g_params.det_model = a.c_str() + 6;
    } else if (a.rfind("--rec=", 0) == 0) {
      g_params.rec_model = a.c_str() + 6;
    } else if (a.rfind("--cls=", 0) == 0) {
      g_params.cls_model = a.c_str() + 6;
    } else if (a.rfind("--dict=", 0) == 0) {
      g_params.dict_file = a.c_str() + 7;
    } else if (a.rfind("--det-side=", 0) == 0) {
      g_params.det_limit_side = atoi(a.c_str() + 11);
    } else if (a.rfind("--models=", 0) == 0) {
      g_models_dir = a.c_str() + 9;
    } else if (a.rfind("--model=", 0) == 0) {
      // 一键切换模型档位:mobile(默认) / server(大模型,更准更慢)
      std::string v = a.c_str() + 8;
      if (v == "server" || v == "big") g_models_dir = "models/server";
      else g_models_dir = "models";
    } else if (a.rfind("--threads=", 0) == 0) {
      g_params.threads = atoi(a.c_str() + 10);
    } else if (a.rfind("--upscale=", 0) == 0) {
      g_params.upscale = (float)atof(a.c_str() + 10);
      if (g_params.upscale < 1.0f) g_params.upscale = 1.0f;
      if (g_params.upscale > 4.0f) g_params.upscale = 4.0f;
    } else if (a.rfind("--min-score=", 0) == 0) {
      g_params.min_score = (float)atof(a.c_str() + 12);
      if (g_params.min_score < 0.0f) g_params.min_score = 0.0f;
      if (g_params.min_score > 1.0f) g_params.min_score = 1.0f;
    } else if (a == "--det-dump") {
      g_params.det_dump = true;  // 打印检测候选框(面积/置信度/是否丢弃)
    } else if (a == "--verify-ssl") {
      g_verify_ssl = true;
    } else if (a.rfind("--ocr-file=", 0) == 0) {
      ocr_file = a.c_str() + 11;  // 本地图片路径:直接识别后退出(排查/压测用)
    } else if (a == "--selftest") {
      selftest = true;
    } else if (a == "-h" || a == "--help") {
      PrintUsage();
      return 0;
    } else if (a[0] != '-') {
      port = atoi(a.c_str());  // 第一个裸参数当作端口
    }
  }
  if (port <= 0 || port > 65535) {
    std::cerr << "端口不合法,改用默认 8080\n";
    port = 8080;
  }

  signal(SIGPIPE, SIG_IGN);
  curl_global_init(CURL_GLOBAL_DEFAULT);

  ResolveDefaultModels(g_params);

  std::string err;
  if (!PaddleOcrInit(g_params, err)) {
    std::cerr << "OCR 初始化失败: " << err << "\n"
              << "排查:\n"
              << "  1. " << g_models_dir
              << "/ 目录里是否有 det/rec onnx 模型和字典 txt(models_fetch.sh)\n"
              << "  2. lib/ 里是否有 libonnxruntime.so(ort_fetch.sh)\n"
              << "  3. 用 ./ocr-server --selftest 单独测试\n";
    return 1;
  }

  if (selftest) {
    LogLine("SELFTEST OK:模型与字典加载正常");
    LogLine("  det: " + g_params.det_model);
    LogLine("  rec: " + g_params.rec_model +
            (g_params.cls_model.empty() ? "  cls: (无)" : "  cls: " + g_params.cls_model));
    LogLine("  dict: " + g_params.dict_file);
    return 0;
  }

  // 本地图片直接识别(CI 回归测试 / 线上排查同一张图用)
  if (!ocr_file.empty()) {
    std::ifstream f(ocr_file.c_str(), std::ios::binary);
    if (!f) {
      std::cerr << "打不开文件: " << ocr_file << "\n";
      return 1;
    }
    std::vector<unsigned char> buf((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
    std::string e, st;
    std::vector<OcrLine> ls;
    std::string t = PaddleOcrRun(buf, e, &st, &ls);
    if (!e.empty()) {
      std::cerr << "识别失败: " << e << "\n";
      return 1;
    }
    for (size_t i = 0; i < ls.size(); ++i) {
      std::cerr << "  box(" << ls[i].x << "," << ls[i].y << " " << ls[i].w << "x"
                << ls[i].h << ") score=" << ls[i].score << "  " << ls[i].text
                << "\n";
    }
    std::cerr << "  stats: " << st << "\n";
    std::cout << t << "\n";
    return 0;
  }

  int sfd = socket(AF_INET, SOCK_STREAM, 0);
  if (sfd < 0) {
    perror("socket");
    return 1;
  }
  int yes = 1;
  setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

  struct sockaddr_in addr;
  memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port);
  if (!host.empty() && inet_pton(AF_INET, host.c_str(), &addr.sin_addr) == 1) {
    // 指定了监听地址
  } else {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  }

  if (bind(sfd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
    perror("bind(端口可能被占用)");
    return 1;
  }
  if (listen(sfd, 128) < 0) {
    perror("listen");
    return 1;
  }

  struct timeval tv;
  tv.tv_sec = 120;
  tv.tv_usec = 0;

  LogLine("OCR 服务已启动 http://" + host + ":" + std::to_string(port));
  LogLine("模型 det=" + g_params.det_model + " rec=" + g_params.rec_model +
          (g_params.cls_model.empty() ? "" : " cls=" + g_params.cls_model));
  LogLine("参数 线程=" + std::to_string(g_params.threads) +
          " det-side=" + std::to_string(g_params.det_limit_side) +
          " min-score=" + std::to_string(g_params.min_score) +
          " upscale=" + std::to_string(g_params.upscale));
  if (g_params.det_model.find("server") != std::string::npos &&
      g_params.det_limit_side > 960)
    LogLine("提示: server 版检测模型建议配 --det-side=960(更强,960 约等于 mobile 1288 的检出),"
            "否则单张检测可能超过 4 秒");
  LogLine("测试: curl 'http://127.0.0.1:" + std::to_string(port) + "/ping'");

  while (true) {
    int cfd = accept(sfd, nullptr, nullptr);
    if (cfd < 0) {
      usleep(20000);
      continue;
    }
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    if (g_active.fetch_add(1) >= 64) {
      g_active--;
      close(cfd);
      continue;
    }

    std::thread([](int fd) {
      HandleConnection(fd);
      close(fd);
      g_active--;
    }, cfd).detach();
  }
  return 0;
}

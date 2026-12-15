// Realtime voice loop in C++. The Python server remains the full app.
// This process speaks the same /voice websocket so the existing page can compare speed.
#include <sherpa-onnx/c-api/cxx-api.h>

#include <openssl/sha.h>
#include <openssl/ssl.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;

constexpr int kRate = 16000;
constexpr int kFrame = 512;
constexpr int kHttpPort = 8080;
constexpr int kHttpsPort = 8443;

int arg_port(const char *name, int fallback) {
  const char *value = std::getenv(name);
  return value && *value ? std::atoi(value) : fallback;
}

int64_t millis_since(clock_type::time_point start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(clock_type::now() - start).count();
}

std::string read_file(const fs::path &path) {
  std::ifstream in(path);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

std::string json_escape(const std::string &text) {
  std::string out;
  out.reserve(text.size() + 8);
  for (unsigned char ch : text) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
          out += buf;
        } else {
          out += static_cast<char>(ch);
        }
    }
  }
  return out;
}

std::string json_get(const std::string &body, const std::string &key) {
  const std::string token = "\"" + key + "\"";
  auto at = body.find(token);
  if (at == std::string::npos) return "";
  at = body.find(':', at + token.size());
  if (at == std::string::npos) return "";
  at = body.find('"', at);
  if (at == std::string::npos) return "";
  std::string out;
  for (size_t i = at + 1; i < body.size(); ++i) {
    if (body[i] == '\\' && i + 1 < body.size()) {
      char n = body[++i];
      if (n == 'n') out += '\n';
      else if (n == 't') out += '\t';
      else out += n;
      continue;
    }
    if (body[i] == '"') break;
    out += body[i];
  }
  return out;
}

std::string strip_sense(std::string text) {
  std::string out;
  for (size_t i = 0; i < text.size();) {
    if (text.compare(i, 2, "<|") == 0) {
      auto end = text.find("|>", i);
      if (end == std::string::npos) break;
      i = end + 2;
      continue;
    }
    out += text[i++];
  }
  while (!out.empty() && (out.front() == ' ' || out.front() == '\n')) out.erase(out.begin());
  while (!out.empty() && (out.back() == ' ' || out.back() == '\n')) out.pop_back();
  return out;
}

std::string b64(const unsigned char *data, int n) {
  static const char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (int i = 0; i < n; i += 3) {
    int v = data[i] << 16;
    if (i + 1 < n) v |= data[i + 1] << 8;
    if (i + 2 < n) v |= data[i + 2];
    out += table[(v >> 18) & 63];
    out += table[(v >> 12) & 63];
    out += i + 1 < n ? table[(v >> 6) & 63] : '=';
    out += i + 2 < n ? table[v & 63] : '=';
  }
  return out;
}

std::string ws_accept(const std::string &key) {
  std::string src = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
  unsigned char md[SHA_DIGEST_LENGTH];
  SHA1(reinterpret_cast<const unsigned char *>(src.data()), src.size(), md);
  return b64(md, SHA_DIGEST_LENGTH);
}

struct Conn {
  int fd = -1;
  SSL *ssl = nullptr;
  std::mutex write_mu;

  ~Conn() { close_all(); }

  void close_all() {
    if (ssl) {
      SSL_shutdown(ssl);
      SSL_free(ssl);
      ssl = nullptr;
    }
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }

  int read_some(char *buf, int n) {
    if (ssl) return SSL_read(ssl, buf, n);
    return ::recv(fd, buf, n, 0);
  }

  bool read_exact(void *data, int n) {
    char *p = static_cast<char *>(data);
    int got = 0;
    while (got < n) {
      int r = read_some(p + got, n - got);
      if (r <= 0) return false;
      got += r;
    }
    return true;
  }

  bool write_all(const void *data, int n) {
    std::lock_guard<std::mutex> lock(write_mu);
    const char *p = static_cast<const char *>(data);
    int sent = 0;
    while (sent < n) {
      int r = ssl ? SSL_write(ssl, p + sent, n - sent) : ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
      if (r <= 0) return false;
      sent += r;
    }
    return true;
  }

  bool send_http(int status, const std::string &type, const std::string &body) {
    std::ostringstream head;
    head << "HTTP/1.1 " << status << (status == 200 ? " OK" : " Unavailable") << "\r\n"
         << "Content-Type: " << type << "\r\n"
         << "Content-Length: " << body.size() << "\r\n"
         << "Cache-Control: no-store\r\nConnection: close\r\n\r\n";
    std::string h = head.str();
    return write_all(h.data(), static_cast<int>(h.size())) && write_all(body.data(), static_cast<int>(body.size()));
  }

  bool send_ws(int opcode, const void *data, int n) {
    unsigned char hdr[10];
    int hlen = 2;
    hdr[0] = 0x80 | (opcode & 0x0f);
    if (n < 126) {
      hdr[1] = static_cast<unsigned char>(n);
    } else if (n < 65536) {
      hdr[1] = 126;
      hdr[2] = (n >> 8) & 0xff;
      hdr[3] = n & 0xff;
      hlen = 4;
    } else {
      hdr[1] = 127;
      for (int i = 0; i < 8; ++i) hdr[2 + i] = (static_cast<unsigned long long>(n) >> (56 - 8 * i)) & 0xff;
      hlen = 10;
    }
    return write_all(hdr, hlen) && (n == 0 || write_all(data, n));
  }

  bool send_json(const std::string &json) { return send_ws(1, json.data(), static_cast<int>(json.size())); }
};

bool llama_up() {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(8081);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  bool ok = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0;
  ::close(fd);
  return ok;
}

std::string http_exchange(const std::string &request) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return "";
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(8081);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return "";
  }
  int sent = 0;
  while (sent < static_cast<int>(request.size())) {
    int r = ::send(fd, request.data() + sent, request.size() - sent, MSG_NOSIGNAL);
    if (r <= 0) {
      ::close(fd);
      return "";
    }
    sent += r;
  }
  std::string raw;
  char buf[4096];
  while (true) {
    int r = ::recv(fd, buf, sizeof(buf), 0);
    if (r <= 0) break;
    raw.append(buf, r);
  }
  ::close(fd);
  return raw;
}

std::string http_body(std::string raw) {
  auto split = raw.find("\r\n\r\n");
  if (split == std::string::npos) return "";
  std::string head = raw.substr(0, split);
  std::string body = raw.substr(split + 4);
  if (head.find("chunked") == std::string::npos) return body;
  std::string out;
  size_t i = 0;
  while (i < body.size()) {
    auto line = body.find("\r\n", i);
    if (line == std::string::npos) break;
    int n = std::strtol(body.c_str() + i, nullptr, 16);
    i = line + 2;
    if (n <= 0 || i + n > body.size()) break;
    out.append(body, i, n);
    i += n + 2;
  }
  return out;
}

struct Engine {
  fs::path root;
  std::optional<sherpa_onnx::cxx::VoiceActivityDetector> vad;
  std::optional<sherpa_onnx::cxx::OfflineRecognizer> asr;
  std::optional<sherpa_onnx::cxx::OfflineTts> kokoro;
  std::optional<sherpa_onnx::cxx::OfflineTts> yue;
  std::optional<sherpa_onnx::cxx::OfflineTts> nan;
  int rate = 24000;
  bool have_yue = false;
  bool have_nan = false;
  std::string llama_key;

  static sherpa_onnx::cxx::OfflineTts make_vits(const fs::path &dir, const std::string &model, const std::string &lexicon,
                                                 const std::string &rules, int threads) {
    sherpa_onnx::cxx::OfflineTtsConfig cfg;
    cfg.model.vits.model = (dir / model).string();
    cfg.model.vits.tokens = (dir / "tokens.txt").string();
    cfg.model.vits.lexicon = lexicon;
    cfg.model.num_threads = threads;
    cfg.rule_fsts = rules;
    cfg.max_num_sentences = 1;
    return sherpa_onnx::cxx::OfflineTts::Create(cfg);
  }

  explicit Engine(const fs::path &project) : root(project) {
    using sherpa_onnx::cxx::OfflineRecognizerConfig;
    using sherpa_onnx::cxx::OfflineTtsConfig;
    using sherpa_onnx::cxx::VadModelConfig;
    auto asr_dir = root / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17";
    auto tts_dir = root / "models/kokoro-multi-lang-v1_1";
    VadModelConfig vad_cfg;
    vad_cfg.sample_rate = kRate;
    vad_cfg.num_threads = 1;
    vad_cfg.silero_vad.model = (root / "models/silero_vad.onnx").string();
    vad_cfg.silero_vad.threshold = 0.65f;
    vad_cfg.silero_vad.min_speech_duration = 0.16f;
    vad_cfg.silero_vad.min_silence_duration = 0.48f;
    vad_cfg.silero_vad.max_speech_duration = 16;
    vad_cfg.silero_vad.window_size = kFrame;
    vad = sherpa_onnx::cxx::VoiceActivityDetector::Create(vad_cfg, 24);

    OfflineRecognizerConfig asr_cfg;
    asr_cfg.model_config.sense_voice.model = (asr_dir / "model.int8.onnx").string();
    asr_cfg.model_config.sense_voice.language = "auto";
    asr_cfg.model_config.sense_voice.use_itn = true;
    asr_cfg.model_config.tokens = (asr_dir / "tokens.txt").string();
    asr_cfg.model_config.num_threads = 3;
    asr = sherpa_onnx::cxx::OfflineRecognizer::Create(asr_cfg);

    OfflineTtsConfig kokoro_cfg;
    kokoro_cfg.model.kokoro.model = (tts_dir / "model.onnx").string();
    kokoro_cfg.model.kokoro.voices = (tts_dir / "voices.bin").string();
    kokoro_cfg.model.kokoro.tokens = (tts_dir / "tokens.txt").string();
    kokoro_cfg.model.kokoro.data_dir = (tts_dir / "espeak-ng-data").string();
    kokoro_cfg.model.kokoro.lexicon = (tts_dir / "lexicon-us-en.txt").string() + "," + (tts_dir / "lexicon-zh.txt").string();
    kokoro_cfg.model.num_threads = 5;
    kokoro_cfg.max_num_sentences = 1;
    std::string rules;
    for (const char *name : {"date-zh.fst", "number-zh.fst", "phone-zh.fst"}) {
      if (fs::is_regular_file(tts_dir / name)) {
        if (!rules.empty()) rules += ",";
        rules += (tts_dir / name).string();
      }
    }
    kokoro_cfg.rule_fsts = rules;
    kokoro = sherpa_onnx::cxx::OfflineTts::Create(kokoro_cfg);
    if (kokoro && kokoro->Get()) rate = kokoro->SampleRate();

    auto yue_dir = root / "models/vits-cantonese-hf-xiaomaiiwn";
    if (fs::is_regular_file(yue_dir / "vits-cantonese-hf-xiaomaiiwn.onnx")) {
      yue = make_vits(yue_dir, "vits-cantonese-hf-xiaomaiiwn.onnx", (yue_dir / "lexicon.txt").string(),
                      (yue_dir / "rule.fst").string(), 3);
      have_yue = yue && yue->Get();
    }
    auto nan_dir = root / "models/vits-mms-nan";
    if (fs::is_regular_file(nan_dir / "model.onnx")) {
      nan = make_vits(nan_dir, "model.onnx", "", "", 2);
      have_nan = nan && nan->Get();
    }
    auto key_path = root / ".runtime/llama.key";
    if (fs::is_regular_file(key_path)) {
      llama_key = read_file(key_path);
      while (!llama_key.empty() && (llama_key.back() == '\n' || llama_key.back() == '\r')) llama_key.pop_back();
    }
  }

  bool ok() const { return vad && vad->Get() && asr && asr->Get() && kokoro && kokoro->Get(); }

  std::string recognize(const std::vector<float> &samples) {
    auto stream = asr->CreateStream();
    stream.AcceptWaveform(kRate, samples.data(), static_cast<int32_t>(samples.size()));
    asr->Decode(&stream);
    return strip_sense(asr->GetResult(&stream).text);
  }

  std::vector<int16_t> pcm_from(const std::vector<float> &samples, int src_rate) {
    std::vector<float> used = samples;
    if (src_rate != rate && src_rate > 0 && !samples.empty()) {
      int n = static_cast<int>(std::llround(samples.size() * static_cast<double>(rate) / src_rate));
      used.assign(n, 0);
      for (int i = 0; i < n; ++i) {
        double pos = i * static_cast<double>(src_rate) / rate;
        int a = static_cast<int>(pos);
        double f = pos - a;
        float s0 = samples[std::min(a, static_cast<int>(samples.size()) - 1)];
        float s1 = samples[std::min(a + 1, static_cast<int>(samples.size()) - 1)];
        used[i] = s0 + (s1 - s0) * static_cast<float>(f);
      }
    }
    std::vector<int16_t> pcm(used.size());
    for (size_t i = 0; i < used.size(); ++i) {
      float s = std::max(-1.f, std::min(1.f, used[i]));
      pcm[i] = static_cast<int16_t>(s * 32767.f);
    }
    return pcm;
  }
};

struct Play {
  Conn *conn = nullptr;
  Engine *engine = nullptr;
  std::atomic<int> *epoch = nullptr;
  int turn = 0;
  const char *lang = "zh";
  int speaker = 3;
  bool first = true;
  clock_type::time_point started{};
};

int tts_callback(const float *samples, int32_t n, float, void *arg) {
  auto *play = static_cast<Play *>(arg);
  if (!play || play->epoch->load() != play->turn || n <= 0) return 0;
  std::vector<float> chunk(samples, samples + n);
  auto pcm = play->engine->pcm_from(chunk, play->engine->rate);
  if (play->first) {
    play->first = false;
    int64_t ms = millis_since(play->started);
    play->conn->send_json("{\"type\":\"perf\",\"turn\":" + std::to_string(play->turn) +
                          ",\"values\":{\"first_audio\":" + std::to_string(ms) + ",\"stage\":\"playback\"}}");
  }
  std::string payload(4 + pcm.size() * 2, '\0');
  uint32_t turn = play->turn;
  std::memcpy(payload.data(), &turn, 4);
  std::memcpy(payload.data() + 4, pcm.data(), pcm.size() * 2);
  play->conn->send_ws(2, payload.data(), static_cast<int>(payload.size()));
  return play->epoch->load() == play->turn ? 1 : 0;
}

std::string system_prompt(const std::string &lang) {
  std::string language = "natural spoken Traditional Chinese (Taiwan)";
  if (lang == "en") language = "natural spoken English";
  else if (lang == "yue") language = "香港口語廣東話，唔好講普通話";
  else if (lang == "nan") language = "台灣口語台語漢字，勿用羅馬字或普通話";
  return "You are 小安, a voice assistant. Reply in " + language +
         ". Use 1 to 3 short spoken sentences. No markdown, emojis, URLs, or LaTeX. "
         "Answer only the latest sentence. 只用口語。";
}

std::string stream_reply(Engine &engine, const std::string &user, const std::string &lang, Play &play, int64_t &ttft_ms,
                         int64_t &llm_ms) {
  std::string payload = std::string("{\"messages\":[{\"role\":\"system\",\"content\":\"") + json_escape(system_prompt(lang)) +
                         "\"},{\"role\":\"user\",\"content\":\"" + json_escape(user) +
                         "\"}],\"max_tokens\":180,\"temperature\":0.3,\"stream\":true}";
  std::ostringstream req;
  req << "POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1\r\n"
      << "Authorization: Bearer " << engine.llama_key << "\r\n"
      << "Content-Type: application/json\r\nConnection: close\r\nContent-Length: " << payload.size() << "\r\n\r\n" << payload;
  auto started = clock_type::now();
  std::string raw = http_exchange(req.str());
  llm_ms = millis_since(started);
  std::string body = http_body(std::move(raw));
  std::string full;
  std::string pending;
  bool saw = false;
  auto flush = [&](bool force) {
    if (pending.empty() || play.epoch->load() != play.turn) return;
    if (!force) {
      char last = pending.back();
      if (std::string("。！？!?\n").find(last) == std::string::npos && pending.size() < 48) return;
    }
    std::string piece = pending;
    pending.clear();
    sherpa_onnx::cxx::OfflineTts *tts = &(*engine.kokoro);
    int sid = play.speaker;
    if (lang == "yue" && engine.have_yue) {
      tts = &(*engine.yue);
      sid = 0;
    } else if (lang == "nan" && engine.have_nan) {
      tts = &(*engine.nan);
      sid = 0;
    } else if (play.conn) {
      // male sid is applied by the caller through play; default female
    }
    auto audio = tts->Generate(piece, sid, 1.02f, lang == "zh" || lang == "en" ? tts_callback : nullptr,
                              lang == "zh" || lang == "en" ? &play : nullptr);
    if ((lang == "yue" || lang == "nan") && play.epoch->load() == play.turn) {
      auto pcm = engine.pcm_from(audio.samples, audio.sample_rate ? audio.sample_rate : engine.rate);
      if (play.first && !pcm.empty()) {
        play.first = false;
        play.conn->send_json("{\"type\":\"perf\",\"turn\":" + std::to_string(play.turn) + ",\"values\":{\"first_audio\":" +
                             std::to_string(millis_since(play.started)) + ",\"stage\":\"playback\"}}");
      }
      std::string packet(4 + pcm.size() * 2, '\0');
      uint32_t turn = play.turn;
      std::memcpy(packet.data(), &turn, 4);
      std::memcpy(packet.data() + 4, pcm.data(), pcm.size() * 2);
      play.conn->send_ws(2, packet.data(), static_cast<int>(packet.size()));
    }
    (void)audio;
  };
  size_t i = 0;
  while ((i = body.find("\"content\":\"", i)) != std::string::npos) {
    i += 11;
    std::string piece;
    for (; i < body.size(); ++i) {
      if (body[i] == '\\' && i + 1 < body.size()) {
        char n = body[++i];
        if (n == 'n') piece += '\n';
        else piece += n;
        continue;
      }
      if (body[i] == '"') break;
      piece += body[i];
    }
    if (!saw && !piece.empty()) {
      saw = true;
      ttft_ms = millis_since(started);
    }
    full += piece;
    pending += piece;
    if (play.epoch->load() != play.turn) break;
    flush(false);
  }
  flush(true);
  return full;
}

const char *pick_lang(const std::string &text, const std::string &current) {
  if (text.find("廣東") != std::string::npos || text.find("粵") != std::string::npos || text.find("cantonese") != std::string::npos)
    return "yue";
  if (text.find("台語") != std::string::npos || text.find("台灣話") != std::string::npos) return "nan";
  if (text.find("英文") != std::string::npos || text.find("English") != std::string::npos || text.find("english") != std::string::npos)
    return "en";
  if (text.find("國語") != std::string::npos || text.find("中文") != std::string::npos) return "zh";
  return current.c_str();
}

struct Session {
  Engine *engine = nullptr;
  Conn *conn = nullptr;
  std::atomic<int> epoch{0};
  std::atomic<bool> alive{true};
  std::mutex job_mu;
  std::condition_variable job_cv;
  std::vector<std::pair<int, std::vector<float>>> mic_jobs;
  std::vector<std::pair<int, std::string>> text_jobs;
  std::string voice = "female";
  std::string language = "zh";
  std::thread worker;

  void start() { worker = std::thread([this] { loop(); }); }

  void stop() {
    alive = false;
    epoch++;
    job_cv.notify_all();
    if (worker.joinable()) worker.join();
  }

  void push_mic(std::vector<float> samples) {
    int turn = ++epoch;
    conn->send_json("{\"type\":\"clear\",\"turn\":" + std::to_string(turn) + "}");
    {
      std::lock_guard<std::mutex> lock(job_mu);
      mic_jobs.push_back({turn, std::move(samples)});
    }
    job_cv.notify_one();
  }

  void push_text(std::string text) {
    int turn = ++epoch;
    conn->send_json("{\"type\":\"clear\",\"turn\":" + std::to_string(turn) + "}");
    {
      std::lock_guard<std::mutex> lock(job_mu);
      text_jobs.push_back({turn, std::move(text)});
    }
    job_cv.notify_one();
  }

  void loop() {
    while (alive) {
      int turn = 0;
      std::vector<float> samples;
      std::string typed;
      {
        std::unique_lock<std::mutex> lock(job_mu);
        job_cv.wait(lock, [&] { return !alive || !mic_jobs.empty() || !text_jobs.empty(); });
        if (!alive) return;
        if (!text_jobs.empty()) {
          turn = text_jobs.front().first;
          typed = std::move(text_jobs.front().second);
          text_jobs.erase(text_jobs.begin());
        } else {
          turn = mic_jobs.front().first;
          samples = std::move(mic_jobs.front().second);
          mic_jobs.erase(mic_jobs.begin());
        }
      }
      if (turn != epoch.load()) continue;
      answer(turn, samples, typed);
    }
  }

  void answer(int turn, const std::vector<float> &samples, const std::string &typed) {
    auto endpoint = clock_type::now();
    conn->send_json("{\"type\":\"state\",\"value\":\"thinking\"}");
    std::string heard = typed;
    int64_t asr_ms = 0;
    if (heard.empty()) {
      auto t = clock_type::now();
      heard = engine->recognize(samples);
      asr_ms = millis_since(t);
    }
    if (turn != epoch.load() || heard.empty()) {
      conn->send_json("{\"type\":\"state\",\"value\":\"listening\"}");
      return;
    }
    std::string lang = language;
    const char *next = pick_lang(heard, lang);
    if (std::string(next) != lang) {
      language = next;
      lang = language;
    }
    conn->send_json("{\"type\":\"user\",\"turn\":" + std::to_string(turn) + ",\"text\":\"" + json_escape(heard) + "\"}");
    conn->send_json("{\"type\":\"begin\",\"turn\":" + std::to_string(turn) + ",\"language\":\"" + lang + "\"}");
    Play play;
    play.conn = conn;
    play.engine = engine;
    play.epoch = &epoch;
    play.turn = turn;
    play.lang = lang.c_str();
    play.speaker = voice == "male" ? 58 : 3;
    play.started = endpoint;
    int64_t ttft = 0;
    int64_t llm_ms = 0;
    auto tts_started = clock_type::now();
    std::string reply = stream_reply(*engine, heard, lang, play, ttft, llm_ms);
    int64_t tts_ms = millis_since(tts_started) > llm_ms ? millis_since(tts_started) - llm_ms : 0;
    if (turn != epoch.load()) return;
    conn->send_json("{\"type\":\"assistant\",\"turn\":" + std::to_string(turn) + ",\"text\":\"" + json_escape(reply) + "\"}");
    conn->send_json("{\"type\":\"end_audio\",\"turn\":" + std::to_string(turn) + "}");
    conn->send_json("{\"type\":\"perf\",\"turn\":" + std::to_string(turn) + ",\"values\":{\"asr\":" + std::to_string(asr_ms) +
                    ",\"llm\":" + std::to_string(ttft) + ",\"llm_total\":" + std::to_string(llm_ms) + ",\"tts\":" +
                    std::to_string(tts_ms) + ",\"stage\":\"ready\"}}");
    conn->send_json("{\"type\":\"state\",\"value\":\"listening\"}");
    std::cout << "turn " << turn << " asr " << asr_ms << "ms ttft " << ttft << "ms llm " << llm_ms << "ms" << std::endl;
  }
};

std::string content_type(const std::string &path) {
  if (path.size() >= 3 && path.compare(path.size() - 3, 3, ".js") == 0) return "text/javascript";
  if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".css") == 0) return "text/css";
  return "text/html; charset=utf-8";
}

void handle_http(Conn &conn, Engine &engine, const std::string &req) {
  auto line_end = req.find("\r\n");
  std::string line = line_end == std::string::npos ? req : req.substr(0, line_end);
  std::string path = "/";
  auto sp1 = line.find(' ');
  auto sp2 = line.find(' ', sp1 == std::string::npos ? 0 : sp1 + 1);
  if (sp1 != std::string::npos && sp2 != std::string::npos) path = line.substr(sp1 + 1, sp2 - sp1 - 1);
  if (path == "/api/health") {
    bool up = llama_up();
    conn.send_http(up ? 200 : 503, "application/json", up ? "{\"ready\":true,\"runtime\":\"cpp\"}" : "{\"ready\":false,\"runtime\":\"cpp\"}");
    return;
  }
  if (path == "/api/llm") {
    conn.send_http(200, "application/json",
                   "{\"current\":\"\",\"phase\":\"idle\",\"percent\":0,\"error\":\"模型切換請改用 python 版\","
                   "\"models\":[]}");
    return;
  }
  if (path == "/") path = "/index.html";
  if (path.find("..") != std::string::npos) {
    conn.send_http(404, "text/plain", "no");
    return;
  }
  fs::path file = engine.root / "web" / path.substr(1);
  if (!fs::is_regular_file(file)) {
    conn.send_http(404, "text/plain", "not found");
    return;
  }
  conn.send_http(200, content_type(path), read_file(file));
}

bool ws_handshake(Conn &conn, const std::string &req) {
  auto at = req.find("Sec-WebSocket-Key:");
  if (at == std::string::npos) return false;
  at += 18;
  while (at < req.size() && req[at] == ' ') ++at;
  auto end = req.find("\r\n", at);
  std::string key = req.substr(at, end - at);
  std::string accept = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
                       ws_accept(key) + "\r\n\r\n";
  return conn.write_all(accept.data(), static_cast<int>(accept.size()));
}

void voice_loop(Conn &conn, Engine &engine, const std::string &req) {
  if (!ws_handshake(conn, req)) return;
  Session session;
  session.engine = &engine;
  session.conn = &conn;
  session.start();
  bool started = false;
  std::string extra;
  while (true) {
    unsigned char hdr[2];
    if (!conn.read_exact(hdr, 2)) break;
    int opcode = hdr[0] & 0x0f;
    uint64_t len = hdr[1] & 0x7f;
    bool masked = hdr[1] & 0x80;
    if (len == 126) {
      unsigned char ext[2];
      if (!conn.read_exact(ext, 2)) break;
      len = (ext[0] << 8) | ext[1];
    } else if (len == 127) {
      unsigned char ext[8];
      if (!conn.read_exact(ext, 8)) break;
      len = 0;
      for (int i = 0; i < 8; ++i) len = (len << 8) | ext[i];
    }
    unsigned char mask[4] = {};
    if (masked && !conn.read_exact(mask, 4)) break;
    if (len > 1 << 20) break;
    std::string payload(len, '\0');
    if (len && !conn.read_exact(payload.data(), static_cast<int>(len))) break;
    if (masked) {
      for (uint64_t i = 0; i < len; ++i) payload[i] ^= mask[i % 4];
    }
    if (opcode == 8) break;
    if (opcode == 9) {
      conn.send_ws(10, payload.data(), static_cast<int>(payload.size()));
      continue;
    }
    if (opcode == 1) {
      std::string type = json_get(payload, "type");
      if (!started) {
        if (type != "start") {
          conn.send_json("{\"type\":\"error\",\"text\":\"請重新整理後再開始通話。\",\"permanent\":true}");
          break;
        }
        std::string voice = json_get(payload, "voice");
        std::string lang = json_get(payload, "language");
        if (voice == "male" || voice == "female") session.voice = voice;
        if (lang == "zh" || lang == "en" || lang == "yue" || lang == "nan") session.language = lang;
        started = true;
        conn.send_json("{\"type\":\"started\",\"rate\":" + std::to_string(engine.rate) + ",\"language\":\"" + session.language +
                       "\",\"voice\":\"" + session.voice + "\",\"paused\":false,\"runtime\":\"cpp\"}");
        conn.send_json("{\"type\":\"state\",\"value\":\"listening\"}");
        continue;
      }
      if (type == "ping") {
        auto id_at = payload.find("\"id\"");
        std::string id = "0";
        if (id_at != std::string::npos) {
          auto colon = payload.find(':', id_at);
          if (colon != std::string::npos) id = std::to_string(std::atoi(payload.c_str() + colon + 1));
        }
        conn.send_json("{\"type\":\"pong\",\"id\":" + id + "}");
      } else if (type == "text") {
        std::string text = json_get(payload, "text");
        if (!text.empty()) session.push_text(text);
      } else if (type == "halt" || type == "unstable") {
        session.epoch++;
        conn.send_json("{\"type\":\"clear\",\"turn\":" + std::to_string(session.epoch.load()) + "}");
        conn.send_json("{\"type\":\"state\",\"value\":\"listening\"}");
      } else if (type == "settings") {
        std::string voice = json_get(payload, "voice");
        std::string lang = json_get(payload, "language");
        if (voice == "male" || voice == "female") session.voice = voice;
        if (lang == "zh" || lang == "en" || lang == "yue" || lang == "nan") session.language = lang;
      }
    } else if (opcode == 2 && started && payload.size() == kFrame * 2) {
      std::vector<float> frame(kFrame);
      const int16_t *pcm = reinterpret_cast<const int16_t *>(payload.data());
      for (int i = 0; i < kFrame; ++i) frame[i] = pcm[i] / 32768.f;
      engine.vad->AcceptWaveform(frame.data(), kFrame);
      while (!engine.vad->IsEmpty()) {
        auto seg = engine.vad->Front();
        engine.vad->Pop();
        session.push_mic(std::move(seg.samples));
      }
    }
  }
  session.stop();
}

int listen_on(int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  int yes = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = INADDR_ANY;
  if (bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    std::perror("bind");
    ::close(fd);
    return -1;
  }
  listen(fd, 8);
  return fd;
}

int bench(Engine &engine) {
  std::vector<float> silent(kRate, 0.f);
  engine.recognize(silent);
  engine.kokoro->Generate("你好", 3, 1.02f);
  auto t = clock_type::now();
  engine.recognize(silent);
  std::cout << "cpp asr_ms " << millis_since(t) << std::endl;
  t = clock_type::now();
  engine.kokoro->Generate("你好，我是小安。", 3, 1.02f);
  std::cout << "cpp tts_ms " << millis_since(t) << std::endl;
  return 0;
}

int main(int argc, char **argv) {
  fs::path root = ".";
  bool do_bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") do_bench = true;
  }
  std::cout << "loading sherpa models" << std::endl;
  Engine engine(root);
  if (!engine.ok()) {
    std::cerr << "C++ voice models failed to load. Run from the humanlike directory." << std::endl;
    return 1;
  }
  std::cout << "runtime cpp rate " << engine.rate << std::endl;
  if (do_bench) return bench(engine);

  SSL_library_init();
  SSL_CTX *ctx = SSL_CTX_new(TLS_server_method());
  bool tls = false;
  fs::path cert = root / ".runtime/certs/cert.pem";
  fs::path key = root / ".runtime/certs/key.pem";
  if (ctx && fs::is_regular_file(cert) && fs::is_regular_file(key) && SSL_CTX_use_certificate_file(ctx, cert.c_str(), SSL_FILETYPE_PEM) == 1 &&
      SSL_CTX_use_PrivateKey_file(ctx, key.c_str(), SSL_FILETYPE_PEM) == 1) {
    tls = true;
  }
  int http = listen_on(arg_port("PORT", kHttpPort));
  int https = tls ? listen_on(arg_port("HTTPS_PORT", kHttpsPort)) : -1;
  if (http < 0) return 1;
  std::cout << "HTTP  :" << arg_port("PORT", kHttpPort) << " runtime cpp" << std::endl;
  if (https >= 0) std::cout << "HTTPS :" << arg_port("HTTPS_PORT", kHttpsPort) << " runtime cpp" << std::endl;

  while (true) {
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(http, &fds);
    int maxfd = http;
    if (https >= 0) {
      FD_SET(https, &fds);
      if (https > maxfd) maxfd = https;
    }
    if (select(maxfd + 1, &fds, nullptr, nullptr, nullptr) < 0) continue;
    bool secure = https >= 0 && FD_ISSET(https, &fds);
    int listen_fd = secure ? https : http;
    int fd = accept(listen_fd, nullptr, nullptr);
    if (fd < 0) continue;
    Conn conn;
    conn.fd = fd;
    if (secure) {
      conn.ssl = SSL_new(ctx);
      SSL_set_fd(conn.ssl, fd);
      if (SSL_accept(conn.ssl) != 1) continue;
    }
    std::string req;
    char buf[2048];
    while (req.find("\r\n\r\n") == std::string::npos) {
      int r = conn.read_some(buf, sizeof(buf));
      if (r <= 0) break;
      req.append(buf, r);
      if (req.size() > 65536) break;
    }
    auto head_end = req.find("\r\n\r\n");
    std::string head = head_end == std::string::npos ? req : req.substr(0, head_end + 4);
    if (head.find("Upgrade: websocket") != std::string::npos || head.find("Upgrade: Websocket") != std::string::npos) {
      voice_loop(conn, engine, head);
    } else {
      handle_http(conn, engine, head);
    }
  }
}

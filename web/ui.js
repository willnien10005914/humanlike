import {cancelCue, cue, prepareOffline, waitInterval} from "/offline.js";

const byId = (id) => document.getElementById(id);
const stage = document.querySelector(".stage");
const login = byId("login"), voice = byId("voice");
const mute = byId("mute"), end = byId("end"), notice = byId("notice");
const halt = byId("halt"), fillers = byId("fillers"), unstable = byId("unstable");
const ask = byId("ask"), askSend = byId("ask-send");
const transcript = byId("transcript");
const mode = byId("attention-mode"), tone = byId("style"), speed = byId("speed");
const sampleRate = byId("sample-rate");
try {
  const savedRate = localStorage.getItem("humanlike-rate");
  if (savedRate === "16000" || savedRate === "24000") sampleRate.value = savedRate;
  if (localStorage.getItem("humanlike-fillers") === "0") {
    fillers.setAttribute("aria-pressed", "false");
    fillers.textContent = "語助詞：關";
  }
} catch { /* private mode */ }
const labels = {
  offline: ["準備通話", "進入通話後，說「小廣同學」就能開始聊天。"],
  connecting: ["連線中", "正在準備麥克風，並連到 Jetson。"],
  reconnecting: ["連線中斷 · 正在重連", "斷線時的話不會送出，連回來後請再說一次。"],
  standby: ["旁聽中", "要跟我說話時，叫我「小廣同學」。"],
  ready: ["等待你說話", "這一輪可以直接接著說，不用再叫我。"],
  listening: ["聆聽中", "你可以自然地說話，不用按住按鈕。"],
  thinking: ["思考中", "仍在收音；球體與下方波形會隨音量跳動。小廣同學正在組織回覆。"],
  playing: ["播放中", "播放不會中斷。要中途停，按「說停止」後說「請停止」或「請關掉」。"],
  searching: ["查資料中", "仍在收音；球體與下方波形會隨音量跳動。"],
  speaking: ["小廣同學說話中", "你可以直接插話。"],
  muted: ["麥克風已靜音", "取消靜音後，說「小廣同學」重新開始。"],
};
const attentionHints = {
  wake: "還沒喚醒，或對話視窗已結束。說「小廣同學」就能開始。",
  semantic: "不用叫名字，小廣同學會判斷這句話是否是對它說的。",
  direct: "直接對話已開啟；小廣同學不會過濾旁人談話。",
  other: "這句聽起來像是在跟別人說話。可以叫「小廣同學」來確認。",
  unclear: "剛才沒有聽清楚，請靠近麥克風再試一次。",
  paused: "小廣同學已暫停回覆。說「小廣同學」可以繼續。",
};
let call = null;
let lastLine = null;

function paintSession() {
  const status = byId("call-status");
  let mode = "idle";
  let text = "未通話";
  if (call?.ending) {
    mode = "ending";
    text = "結束中";
  } else if (call?.watching) {
    mode = "watch";
    text = "旁聽";
  } else if (call?.ptt) {
    mode = "ptt";
    text = "按住";
  } else if (call && !call.startedOnce) {
    mode = "live";
    text = "連線";
  } else if (call?.startedOnce) {
    mode = "live";
    text = "通話";
  }
  status.dataset.mode = mode;
  status.textContent = text;
}

function showHeard(text) {
  const el = byId("live-stt");
  if (!text) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.hidden = false;
  el.textContent = text;
}

function state(name) {
  if (!Object.hasOwn(labels, name)) return;
  stage.dataset.state = name;
  byId("status").textContent = labels[name][0];
  byId("hint").textContent = call?.watching
    ? "另一台正在通話。這台只能看狀態和文字，不能說話或操作。對方結束通話後即可開始。"
    : (name === "standby" || (name === "ready" && mode.value === "direct"))
      ? attentionHints[call?.attention] || labels[name][1] : labels[name][1];
  // Keep live mic level during thinking so the orb/meter still prove the mic works.
  if (name === "offline" || name === "muted" || name === "connecting") {
    stage.style.setProperty("--level", ".05");
  }
  if (call?.ptt === "hold" || call?.ptt === "record") {
    byId("status").textContent = "按住說話";
    byId("hint").textContent = "請繼續按住。低音提示之後說話，放開就送出。";
    stage.dataset.ptt = "1";
  } else if (!call?.ptt) {
    delete stage.dataset.ptt;
  }
  if (name === "listening" && !byId("live-stt").textContent) showHeard("正在聽…");
  paintSession();
}

function paintMicLevel(level) {
  const value = Math.min(1, Math.max(0, Number(level) || 0));
  stage.style.setProperty("--level", value.toFixed(2));
  stage.classList.toggle("mic-hot", value > 0.08);
}

function message(text) {
  notice.hidden = !text;
  notice.textContent = text || "";
}

function send(c, data) {
  if (c.ws?.readyState === WebSocket.OPEN) c.ws.send(JSON.stringify(data));
}

function settings() {
  return {
    voice: voice.value, style: tone.value, speed: Number(speed.value), mode: mode.value,
    fillers: fillers.getAttribute("aria-pressed") === "true",
    rate: Number(sampleRate.value),
  };
}

function paintFillers(on) {
  fillers.setAttribute("aria-pressed", String(!!on));
  fillers.textContent = on ? "語助詞：開" : "語助詞：關";
  try { localStorage.setItem("humanlike-fillers", on ? "1" : "0"); } catch { /* private mode */ }
}

async function memoryKey() {
  const hex = bytes => Array.from(bytes, n => n.toString(16).padStart(2, "0")).join("");
  const phrase = byId("memory").value;
  if (phrase) {
    const bytes = new TextEncoder().encode(`humanlike:memory:${phrase}`);
    return hex(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)));
  }
  const key = hex(crypto.getRandomValues(new Uint8Array(32)));
  try {
    const saved = localStorage.getItem("humanlike-memory");
    if (saved) return saved;
    localStorage.setItem("humanlike-memory", key);
  } catch { /* Private browsers may only retain memory until the tab closes. */ }
  return key;
}

function language(c, data) {
  if (["zh", "en", "yue", "nan"].includes(data?.language)) {
    c.language = data.language;
    try { localStorage.setItem("humanlike-language", c.language); } catch { /* private mode */ }
  }
  const names = {zh: "國語", en: "英文", yue: "廣東話", nan: "台語"};
  byId("lang-chip").textContent = names[c.language] || "國語";
  paintSession();
  byId("cantonese").hidden = c.language !== "yue";
  byId("taiwanese").hidden = c.language !== "nan";
  const locked = c.language === "yue" || c.language === "nan";
  voice.disabled = locked;
  if (data.voice === "male" || data.voice === "female") {
    voice.value = data.voice;
  } else if (locked) {
    voice.value = "male";
  }
}

function paintModelProgress(data) {
  const box = byId("download");
  const bar = byId("download-bar");
  if (!data || data.phase === "idle" || data.phase === "ready") {
    hideDownload();
    return;
  }
  if (data.phase === "error") {
    hideDownload();
    message(data.error || "更換模型失敗。");
    return;
  }
  const labels = {download: "正在下載模型", load: "正在載入模型"};
  box.hidden = false;
  byId("download-label").textContent = `${labels[data.phase] || "更換模型"} ${Number(data.percent) || 0}%`;
  bar.style.width = `${Math.max(0, Math.min(100, Number(data.percent) || 0))}%`;
}

let llmPoll = 0;
function watchModel() {
  clearInterval(llmPoll);
  llmPoll = setInterval(async () => {
    try {
      const data = await fetch("/api/llm").then((response) => response.json());
      paintModelProgress(data);
      if (data.phase === "ready") {
        clearInterval(llmPoll);
        if (!call) message("模型已就緒，請按開始通話。");
        if (data.current) byId("llm").value = data.current;
      } else if (data.phase === "error" || data.phase === "idle") {
        clearInterval(llmPoll);
        if (data.current) byId("llm").value = data.current;
      }
    } catch { /* keep polling until the server answers */ }
  }, 1000);
}

function paintPlan(c, plan) {
  const box = byId("plan");
  if (!plan || plan.status === "CANCELLED") {
    box.hidden = true;
    c.planId = null;
    return;
  }
  c.planId = plan.id;
  box.hidden = false;
  const titles = {
    RESEARCHING: "正在研究計畫",
    READY_FOR_REVIEW: "計畫好了",
    COMPLETED: "已記錄同意",
    FAILED: "計畫沒有完成",
  };
  byId("plan-title").textContent = titles[plan.status] || plan.title || "計畫";
  byId("plan-body").textContent = plan.body || plan.title || "";
  byId("plan-execute").hidden = plan.status !== "READY_FOR_REVIEW";
}

function seconds(ms) {
  return Number.isFinite(ms) ? `${(ms / 1000).toFixed(2)} s` : "—";
}

function renderPerf(c) {
  const m = c.metrics;
  for (const key of ["asr", "attention", "retrieval", "search", "llm", "tts"]) {
    byId(`metric-${key}`).textContent = seconds(m[key]);
  }
  byId("metric-network").textContent = seconds(c.rtt);
  byId("metric-voice").textContent = Number.isFinite(m.similarity)
    ? `${m.similarity.toFixed(2)} / ${Number.isFinite(m.volume_gap) ? `${m.volume_gap > 0 ? "+" : ""}${m.volume_gap.toFixed(1)} dB` : "—"}` : "—";
  const e2e = byId("metric-e2e");
  if (e2e) e2e.textContent = seconds(m.first_audio);
  byId("metric-recording").textContent = `${seconds(m.recording)} / ${seconds(m.vad_silence)}`;
  byId("metric-answer").textContent = `${seconds(m.first_audio)} / ${seconds(m.answer)}`;
  const tps = Number.isFinite(m.llm_tps) ? `${m.llm_tps.toFixed(1)} tok/s` : "—";
  const ttft = seconds(m.ttft ?? m.llm);
  const total = seconds(m.llm_total);
  byId("metric-tps").textContent = `${tps} · 首 token ${ttft} · 生成 ${total}`;
  byId("metric-buffer").textContent =
    `${seconds(m.buffer)} · 佇列 ${Number.isFinite(m.queue) ? m.queue : "—"} · ${m.stage || "—"}`;
  const names = {asr: "錄音後的語音辨識", attention: "注意力判斷", search: "外部搜尋",
    llm: "LLM 首字推論", tts: "首段語音合成"};
  const slowest = Object.keys(names).filter((key) => Number.isFinite(m[key]))
    .sort((a, b) => m[b] - m[a])[0];
  let summary = Number.isFinite(m.first_audio)
    ? `聽完問題到開始出聲 ${seconds(m.first_audio)}。`
    : "說一句話，就能看到錄音、網路和本機推論各花多久。";
  if (slowest) summary += ` 最慢步驟：${names[slowest]}（${seconds(m[slowest])}）。`;
  if (c.dropped) summary += ` 手機端偵測到 ${c.dropped} 個音訊封包因網路積壓未送出。`;
  else if (c.rtt > 350) summary += " 網路往返也偏高。";
  byId("perf-summary").textContent = summary;
}

function voiceCue(c, kind, after) {
  if (c.attention === "paused" || c.muted || !c.audio || c.textOnly) return;
  cue(c, kind, {voice: voice.value, speed: Number(speed.value), language: c.language},
    message, after);
}

function repeatOffline(c) {
  if (call !== c || c.online) return;
  c.cueTimer = setTimeout(() => {
    if (call === c && !c.online) voiceCue(c, "waiting", () => repeatOffline(c));
  }, waitInterval());
}

function retry(c) {
  clearTimeout(c.connectionTimer);
  clearInterval(c.heartbeat);
  c.heartbeat = 0;
  clearTimeout(c.retryTimer);
  const old = c.ws;
  c.ws = null;
  if (old && old.readyState < WebSocket.CLOSING) old.close();
  if (call !== c) return;
  if (c.watching) {
    if (c.watchEnded) return;
    const delay = Math.min(8000, 1000 * (2 ** c.retries++));
    c.retryTimer = setTimeout(() => { if (call === c && c.watching && !c.watchEnded) connect(c); }, delay);
    return;
  }
  if (!c.startedOnce) {
    stop(c, "連不到 Jetson。請確認 Pinggy 網址仍然有效。");
    return;
  }
  if (c.online) {
    c.online = false;
    c.rate = 0;
    c.work = false;
    c.rtt = undefined;
    renderPerf(c);
    clearAudio(c);
    state("reconnecting");
    message(c.language === "en" ? "I'm offline. Trying to reconnect." : "我目前離線，正在重新連線。");
    voiceCue(c, "lost", () => repeatOffline(c));
  }
  const delay = Math.min(8000, 1000 * (2 ** c.retries++));
  c.retryTimer = setTimeout(() => { if (call === c) connect(c); }, delay);
}

function connect(c) {
  const url = new URL("/voice", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = c.ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    if (call === c && c.ws === ws) send(c, {
      type: "start", watch: !!c.watching, memory: c.memory, ...settings(), language: c.language,
      muted: c.hasMic ? !!c.muted : true,
    });
  };
  ws.onmessage = (e) => {
    if (call === c && c.ws === ws) receive(c, e);
  };
  ws.onclose = () => {
    if (call !== c || c.ws !== ws) return;
    if (c.watching) {
      if (!c.watchEnded) retry(c);
      return;
    }
    if (clipQueued(c)) {
      c.ws = null;
      c.resumeAfterClip = true;
      return;
    }
    retry(c);
  };
  c.connectionTimer = setTimeout(() => { if (call === c && c.ws === ws) retry(c); }, 10000);
}

function clipQueued(c) {
  return !!(c?.audio && (c.sources.size || c.next > c.audio.currentTime + 0.2));
}

let downloadTimer = 0;

function playbackBarVisible() {
  const box = byId("download");
  if (box.hidden) return false;
  const label = byId("download-label").textContent || "";
  return label.startsWith("正在播放") || label.startsWith("播放完成");
}

function hideDownload() {
  clearTimeout(downloadTimer);
  byId("download").hidden = true;
  byId("download-bar").style.width = "0";
}

function heartbeat(c) {
  const now = performance.now();
  // A song or news clip fills the tunnel. Don't call that delay an outage.
  if (now - c.lastPong > (clipQueued(c) ? 90000 : 20000)) {
    if (c.watching) retry(c);
    else if (clipQueued(c)) c.resumeAfterClip = true;
    else retry(c);
    return;
  }
  c.pingId++;
  c.pingSent = now;
  send(c, {type: "ping", id: c.pingId});
  if (c.watching) return;
  if (fillers.getAttribute("aria-pressed") === "true" && c.work && !c.sources.size && !c.cue && !c.warned && now - c.lastProgress > 12000) {
    c.warned = true;
    voiceCue(c, "waiting");
  }
}

function paintLine(type, text, turn) {
  transcript.querySelector(".placeholder")?.remove();
  if (type !== "assistant" || lastLine?.turn !== turn || lastLine.type !== type) {
    const row = document.createElement("p"), who = document.createElement("span");
    const span = document.createElement("span");
    who.className = "speaker";
    who.textContent = type === "user" ? (call?.watching ? "對方" : "你") : "小廣同學";
    row.append(who, span);
    transcript.append(row);
    lastLine = {type, turn, span};
    while (transcript.childElementCount > 40) transcript.firstElementChild.remove();
  }
  lastLine.span.textContent = text;
  if (type === "user") showHeard(`聽到：${text}`);
  transcript.scrollTop = transcript.scrollHeight;
  lastLine.span.parentElement?.scrollIntoView({block: "nearest"});
}

function showSources(items) {
  const row = document.createElement("p");
  row.textContent = "來源：";
  items.forEach((item, index) => {
    if (!/^https?:\/\//i.test(item.url)) return;
    const link = document.createElement("a");
    link.href = item.url;
    link.textContent = `[${index + 1}] ${item.title}`;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    row.append(link, " ");
  });
  transcript.append(row);
}

function flushPlayback(c) {
  cancelCue(c);
  clearTimeout(c.cueTimer);
  c.cueTimer = 0;
  c.work = false;
  c.warned = false;
  c.finished = false;
  c.dropped = 0;
  releaseFloor(c);
}

function clearAudio(c) {
  clearTimeout(c.ackTimer);
  for (const source of c.sources) {
    source.onended = null;
    try { source.stop(); } catch {}
    source.disconnect();
  }
  c.sources.clear();
  c.next = 0;
  c.finished = false;
}

function finishIfPlayed(c) {
  if (c.finished && !c.sources.size) {
    if (playbackBarVisible()) hideDownload();
    c.finished = false;
    const turn = c.turn;
    const settle = Math.max(.05, Math.min(.25, c.audio.outputLatency || .05));
    c.ackTimer = setTimeout(() => {
      if (call !== c || c.turn !== turn) return;
      if (c.online) send(c, {type: "played", turn});
      if (c.resumeAfterClip) {
        c.resumeAfterClip = false;
        retry(c);
      }
    }, settle * 1000);
  }
}

function play(c, pcm) {
  if (pcm.byteLength < 6 || (pcm.byteLength - 4) % 2 !== 0 || !c.rate || !c.audio || c.textOnly) return;
  // Mute only silences playback when a mic session is active; typing-only still hears replies.
  if (c.hasMic && c.muted && !c.holdPlay) return;
  const data = new DataView(pcm);
  const turn = data.getUint32(0, true);
  if (c.holdPlay) {
    if (c.mediaTurn != null && turn !== c.mediaTurn) return;
  } else if (turn !== c.turn) return;
  if (c.cue) cancelCue(c);
  c.lastProgress = performance.now();
  state(c.holdPlay ? "playing" : "speaking");
  const buffer = c.audio.createBuffer(1, (pcm.byteLength - 4) / 2, c.rate);
  const out = buffer.getChannelData(0);
  for (let i = 0; i < out.length; i++) out[i] = data.getInt16(4 + 2 * i, true) / 32768;
  const source = c.audio.createBufferSource();
  source.buffer = buffer;
  source.connect(c.audio.destination);
  source.onended = () => {
    source.disconnect();
    c.sources.delete(source);
    if (c.holdPlay) {
      if (c.finished) finishIfPlayed(c);
      if (stage.dataset.state !== "playing") state("playing");
      return;
    }
    if (c.finished) finishIfPlayed(c);
    else if (!c.sources.size && !c.muted && stage.dataset.state === "speaking") {
      state(c.waitState);
    }
  };
  c.sources.add(source);
  if (c.next < c.audio.currentTime) c.next = c.audio.currentTime + (c.holdPlay ? .02 : .01);
  if (c.metrics.buffer === undefined) {
    c.metrics.buffer = Math.max(0, (c.next - c.audio.currentTime) * 1000);
    renderPerf(c);
  }
  source.start(c.next);
  c.next += buffer.duration;
}

function resetTranscript() {
  transcript.replaceChildren();
  const placeholder = document.createElement("p");
  placeholder.className = "placeholder";
  placeholder.textContent = "小廣同學只會顯示它打算回覆的對話。";
  transcript.append(placeholder);
  lastLine = null;
  showHeard("");
}

function stop(c, error) {
  if (call !== c) return;
  call = null;
  clearTimeout(c.connectionTimer);
  clearTimeout(c.pttTimer);
  clearTimeout(c.retryTimer);
  clearInterval(c.heartbeat);
  clearTimeout(c.cueTimer);
  clearTimeout(c.endTimer);
  cancelCue(c);
  clearAudio(c);
  hideDownload();
  c.pendingMic = [];
  if (c.ws && c.ws.readyState < WebSocket.CLOSING) c.ws.close();
  c.capture?.disconnect();
  c.stream?.getTracks().forEach((track) => { track.onended = null; track.stop(); });
  if (c.audio?.state !== "closed") c.audio?.close().catch(() => {});
  login.hidden = false;
  language(c, {});
  tone.disabled = mode.disabled = speed.disabled = sampleRate.disabled = false;
  byId("llm").disabled = false;
  byId("memory").disabled = false;
  byId("applied").hidden = true;
  clearTimeout(c.appliedTimer);
  resetTranscript();
  renderPerf({metrics: {}});
  end.setAttribute("aria-label", "結束通話");
  end.classList.remove("ptt");
  delete stage.dataset.ptt;
  byId("start").disabled = false;
  mute.disabled = end.disabled = halt.disabled = fillers.disabled = unstable.disabled =
    ask.disabled = askSend.disabled = true;
  mute.setAttribute("aria-pressed", "false");
  mute.textContent = "靜音";
  state("offline");
  paintSession();
  message(error);
}

function releaseLocalMedia(c) {
  c.pendingMic = [];
  c.capture?.disconnect();
  c.mic?.disconnect();
  c.stream?.getTracks().forEach((track) => { track.onended = null; track.stop(); });
  c.stream = c.capture = c.mic = null;
  c.hasMic = false;
  if (c.audio?.state !== "closed") c.audio?.close().catch(() => {});
  c.audio = null;
  c.textOnly = true;
}

function showWatch(c, data) {
  c.watching = true;
  c.online = false;
  releaseLocalMedia(c);
  clearTimeout(c.connectionTimer);
  login.hidden = true;
  mute.disabled = end.disabled = halt.disabled = fillers.disabled = unstable.disabled =
    ask.disabled = askSend.disabled = true;
  voice.disabled = tone.disabled = mode.disabled = speed.disabled = sampleRate.disabled = true;
  byId("llm").disabled = true;
  byId("memory").disabled = true;
  transcript.closest("details").open = true;
  resetTranscript();
  for (const line of data.lines || []) {
    if (line?.text) paintLine(line.type === "assistant" ? "assistant" : "user", line.text, line.turn);
  }
  state(data.state || "standby");
  message("另一台正在通話。這台只能看狀態和文字，不能互動。");
  if (!c.heartbeat) {
    c.lastPong = performance.now();
    c.pingId = 0;
    c.heartbeat = setInterval(() => heartbeat(c), 2000);
  }
}

function receive(c, event) {
  if (call !== c) return;
  if (c.watching && event.data instanceof ArrayBuffer) return;
  if (event.data instanceof ArrayBuffer) {
    const turn = event.data.byteLength >= 4 ? new DataView(event.data).getUint32(0, true) : c.turn;
    if (c.turn && turn !== c.turn) return;
    play(c, event.data);
    return;
  }
  const data = JSON.parse(event.data);
  switch (data.type) {
    case "rate":
      c.rate = data.value;
      break;
    case "started":
      clearTimeout(c.connectionTimer);
      clearInterval(c.heartbeat);
      const reconnect = c.startedOnce;
      c.startedOnce = c.online = true;
      c.retries = 0;
      c.rate = data.rate;
      language(c, data);
      c.attention = data.paused ? "paused" : mode.value;
      c.lastPong = performance.now();
      c.pingId = 0;
      c.turn = 0;
      c.perfTurn = null;
      if (!reconnect) transcript.replaceChildren();
      lastLine = null;
      login.hidden = true;
      mute.disabled = halt.disabled = fillers.disabled = unstable.disabled =
        ask.disabled = askSend.disabled = false;
      if (!c.hasMic) {
        mute.disabled = true;
        mute.textContent = "無麥克風";
      }
      transcript.closest("details").open = true;
      cancelCue(c);
      prepareOffline();
      state(c.hasMic ? "standby" : "ready");
      if (!c.hasMic && !reconnect) {
        message(c.hasSpeaker
          ? "目前無麥克風，可用下方打字與小廣同學對話（回覆仍會播音）。"
          : "目前無麥克風／喇叭，可用下方打字與小廣同學對話（回覆只顯示文字）。");
        byId("hint").textContent = "打字模式：在下方輸入問題後按送出。";
      } else if (reconnect) {
        message(c.language === "en" ? "Reconnected. Please say that again." : "已重新連線，剛才未送出的話請再說一次。");
        voiceCue(c, "back");
      }
      heartbeat(c);
      c.heartbeat = setInterval(() => heartbeat(c), 2000);
      flushMic(c);
      break;
    case "watching":
      showWatch(c, data);
      break;
    case "watch_ended":
      c.watchEnded = true;
      stop(c, "對方已結束通話，可以開始通話。");
      break;
    case "error":
      if (c.watching) break;
      if (c.startedOnce && !data.permanent) retry(c);
      else stop(c, data.text);
      break;
    case "pong":
      c.lastPong = performance.now();
      if (data.id === c.pingId) {
        c.rtt = c.lastPong - c.pingSent;
        renderPerf(c);
      }
      break;
    case "applied": {
      const styles = {polite: "禮貌", annoyed: "有點不悅", happy: "開心", sad: "悲傷"};
      const modes = {wake: "喚醒後對話", semantic: "免喚醒・語意判斷", direct: "直接對話"};
      if (typeof data.fillers === "boolean") paintFillers(data.fillers);
      const el = byId("applied");
      el.textContent = `已套用：${styles[data.style] || ""}、${Number(data.speed).toFixed(2)}×、${modes[data.mode] || ""}、語助詞${data.fillers ? "開" : "關"}、${Number(data.rate) === 16000 ? "16 kHz" : "24 kHz"}。從下一句回覆開始生效，不需要重連。`;
      el.hidden = false;
      clearTimeout(c.appliedTimer);
      c.appliedTimer = setTimeout(() => { el.hidden = true; }, 6000);
      break;
    }
    case "attention":
      c.attention = data.reason;
      if (stage.dataset.state === "standby" || stage.dataset.state === "ready") state(stage.dataset.state);
      break;
    case "perf":
      if (c.perfTurn !== data.turn) {
        c.perfTurn = data.turn;
        c.metrics = {};
      }
      Object.assign(c.metrics, data.values);
      renderPerf(c);
      break;
    case "state":
      if (c.holdPlay) break;
      if (data.value === "thinking" || data.value === "searching") c.waitState = data.value;
      state(data.value);
      break;
    case "ptt":
      if (c.watching) break;
      if (data.phase === "tone") {
        if (navigator.vibrate) navigator.vibrate([260, 80, 260, 80, 520]);
      } else if (data.phase === "record" && (c.ptt === "hold" || c.ptt === "record")) {
        c.ptt = "record";
        c.pttFrames ||= [];
        showHeard("請在提示音後說話，放開即送出");
        state(stage.dataset.state || "ready");
      } else if (data.phase === "idle" && c.ptt === "sent") {
        leavePtt(c);
        if (!byId("live-stt").textContent) showHeard("正在聽…");
      }
      break;
    case "begin":
      if (c.holdPlay) break;
      language(c, data);
      c.work = true;
      c.warned = false;
      c.lastProgress = performance.now();
      message("");
      if (c.turn !== data.turn) clearAudio(c);
      c.turn = data.turn;
      c.waitState = "thinking";
      break;
    case "clear":
      if (c.watching) {
        resetTranscript();
        break;
      }
      if (c.ending) break;
      c.holdPlay = false;
      c.hearStop = false;
      c.pausePlay = false;
      c.work = false;
      c.finished = false;
      c.warned = false;
      cancelCue(c);
      clearTimeout(c.cueTimer);
      c.cueTimer = 0;
      clearAudio(c);
      if (data.turn != null) c.turn = data.turn;
      c.waitState = "ready";
      state("ready");
      break;
    case "llm":
      if (c.watching) break;
      paintModelProgress(data);
      if (data.phase === "ready") stop(c, "模型已就緒，請按開始通話。");
      else if (data.phase === "error") stop(c, data.error || "更換模型失敗，請再按開始通話。");
      break;
    case "end_audio":
      if (c.turn === data.turn) {
        c.work = false;
        c.finished = true;
        // Don't leave the orb on「思考中」while the last audio drains or in text-only mode.
        c.waitState = "ready";
        if (!c.sources.size) state("ready");
        finishIfPlayed(c);
      }
      break;
    case "forgotten":
      resetTranscript();
      if (c.ending) stop(c);
      break;
    case "user":
    case "assistant":
      // Drop late chunks from a halted / superseded turn.
      if (!c.watching && c.turn && data.turn != null && data.turn !== c.turn) break;
      c.lastProgress = performance.now();
      paintLine(data.type, data.text, data.turn);
      break;
    case "sources":
      if (c.watching) {
        showSources(data.items || []);
        break;
      }
      if (c.holdPlay) break;
      c.waitState = "thinking";
      if (stage.dataset.state === "searching") state("thinking");
      showSources(data.items);
      break;
    case "download": {
      const box = byId("download");
      const bar = byId("download-bar");
      if (data.phase === "hide") {
        hideDownload();
        break;
      }
      clearTimeout(downloadTimer);
      const pct = Math.max(0, Math.min(100, Number(data.percent) || 0));
      byId("download-label").textContent = data.label || "下載中";
      bar.style.width = `${pct}%`;
      const playback = (data.label || "").startsWith("播放完成") || (data.label || "").startsWith("正在播放");
      if (data.phase === "done" && playback && !clipQueued(c)) {
        hideDownload();
      } else if (data.phase === "done" && !playback) {
        bar.style.width = "100%";
        downloadTimer = setTimeout(() => { if (call === c) hideDownload(); }, 1200);
      } else {
        box.hidden = false;
      }
      break;
    }
    case "floor":
      if (c.watching) break;
      c.holdPlay = !!data.hold;
      if (c.holdPlay) {
        c.hearStop = false;
        c.pausePlay = false;
        c.mediaTurn = c.turn;
        state("playing");
        mute.textContent = "說停止";
        mute.setAttribute("aria-pressed", "false");
        message("播放繼續。按「說停止」後，說「請停止」、「請關掉」或 please turn off the music 才會停。");
      } else {
        c.hearStop = false;
        c.pausePlay = false;
        mute.textContent = c.muted ? "取消靜音" : "靜音";
        mute.setAttribute("aria-pressed", String(!!c.muted));
        message("");
        if (playbackBarVisible()) hideDownload();
        send(c, {type: "mute", value: !!c.muted});
      }
      break;
    case "voice":
      if (data.value === "male" || data.value === "female") voice.value = data.value;
      break;
    case "plan":
      paintPlan(c, data.plan);
      break;
    case "notice":
      if (c.watching) break;
      c.work = false;
      message(data.text);
      if (data.kind === "temporary" && !c.sources.size && !c.warned) voiceCue(c, "waiting");
      break;
  }
}

function micConstraints() {
  return {video: false, audio: {
    channelCount: {ideal: 1}, echoCancellation: true, noiseSuppression: true, autoGainControl: true,
  }};
}

function flushMic(c) {
  const queued = c.pendingMic;
  if (!queued?.length || !c.rate || c.ws?.readyState !== WebSocket.OPEN) return;
  c.pendingMic = [];
  for (const buffer of queued) {
    if (c.ws.bufferedAmount > 8192) { c.dropped++; break; }
    c.ws.send(buffer);
  }
}

async function attachMicrophone(c, presetStream) {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    return false;
  }
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return false;
  c.audio = new Ctx({latencyHint: "interactive"});
  const unlock = c.audio.resume().then(() => true, () => false);
  const stream = presetStream || await navigator.mediaDevices.getUserMedia(micConstraints());
  if (call !== c) {
    stream.getTracks().forEach((track) => track.stop());
    return false;
  }
  c.stream = stream;
  if (!await unlock) throw new Error("AudioContext did not start");
  await c.audio.audioWorklet.addModule("/audio.js");
  if (call !== c) return false;
  c.capture = new AudioWorkletNode(c.audio, "voice-capture");
  c.mic = c.audio.createMediaStreamSource(stream);
  c.mic.connect(c.capture).connect(c.audio.destination);
  stream.getAudioTracks()[0].onended = () => {
    if (call !== c) return;
    c.hasMic = false;
    c.muted = true;
    message("麥克風已中斷，仍可用打字繼續。");
    mute.disabled = true;
    mute.textContent = "無麥克風";
  };
  c.capture.port.onmessage = ({data}) => {
    if (call !== c) return;
    // Always paint level while the mic is open (including thinking/searching).
    if (!c.muted || c.holdPlay || c.ptt) paintMicLevel(data.level * 12);
    // Keep speech said while the socket is still opening, or the first wake is only a tail.
    if (!c.rate || c.ws?.readyState !== WebSocket.OPEN) {
      if (!c.muted && !c.cue && data.buffer) {
        (c.pendingMic ||= []).push(data.buffer);
        if (c.pendingMic.length > 60) c.pendingMic.shift();
      }
      return;
    }
    flushMic(c);
    if (c.ptt === "record" && data.buffer) {
      (c.pttFrames ||= []).push(data.buffer);
      if (c.pttFrames.length > 640) c.pttFrames.shift();
    }
    if (c.ptt || c.cue) return;
    if (c.holdPlay ? !c.hearStop : c.muted) return;
    if (c.ws.bufferedAmount > 8192) { c.dropped++; return; }
    c.ws.send(data.buffer);
  };
  c.hasMic = true;
  c.hasSpeaker = true;
  return true;
}

async function attachSpeakerOnly(c) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return false;
  try {
    c.audio = new Ctx({latencyHint: "interactive"});
    await c.audio.resume().catch(() => {});
    c.hasSpeaker = c.audio.state === "running" || c.audio.state === "suspended";
    return c.hasSpeaker;
  } catch {
    c.audio = null;
    return false;
  }
}

login.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (call) return;
  const c = {
    muted: false, holdPlay: false, hearStop: false, pausePlay: false, turn: 0, rate: 0, next: 0, finished: false,
    waitState: "thinking", sources: new Set(), online: false, startedOnce: false, retries: 0,
    language: ["zh", "en", "yue", "nan"].includes(localStorage.getItem("humanlike-language"))
      ? localStorage.getItem("humanlike-language") : "zh", metrics: {}, dropped: 0, hasMic: false, hasSpeaker: false, textOnly: false,
  };
  call = c;
  message("");
  renderPerf(c);
  state("connecting");
  byId("start").disabled = true;
  end.disabled = false;
  try {
    let micError = null;
    try {
      if (!await attachMicrophone(c)) micError = {name: "UnsupportedError"};
    } catch (error) {
      micError = error;
      console.warn("Voice setup:", error.name, error.message);
      c.stream?.getTracks().forEach((track) => track.stop());
      c.capture?.disconnect();
      c.mic?.disconnect();
      c.stream = c.capture = c.mic = null;
      if (c.audio?.state !== "closed") await c.audio.close().catch(() => {});
      c.audio = null;
      c.hasMic = false;
    }
    if (!c.hasMic) {
      // Tell the server not to expect mic frames; keep local muted=false so TTS can still play.
      c.muted = false;
      if (!c.audio) await attachSpeakerOnly(c);
      c.textOnly = !c.hasSpeaker;
      if (micError?.name === "NotAllowedError") {
        message("未允許麥克風，改用打字模式。若要語音請重新整理並允許權限。");
      } else if (micError?.name === "NotFoundError") {
        message("找不到麥克風，改用打字模式。");
      } else if (!window.isSecureContext) {
        message(`目前不是 HTTPS，改用打字模式。語音請開 https://${location.hostname}:8443`);
      } else {
        message("無法開啟麥克風，改用打字模式。");
      }
    }
    c.memory = await memoryKey();
    await prepareOffline();
    if (call === c) connect(c);
  } catch (error) {
    console.warn("Start failed:", error);
    stop(c, "無法開始通話，請稍後再試。");
  }
});

byId("llm").addEventListener("change", () => {
  if (call?.watching) return;
  const id = byId("llm").value;
  if (call?.online) send(call, {type: "llm", value: id});
  else {
    fetch("/api/llm", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({id}),
    }).catch(() => message("現在無法更換模型。"));
    watchModel();
  }
});
fetch("/api/llm").then((response) => response.json()).then((data) => {
  if (data.current && byId("llm").querySelector(`option[value="${data.current}"]`)) byId("llm").value = data.current;
}).catch(() => {});
for (const el of [voice, tone, mode, speed, sampleRate]) {
  el.addEventListener("change", () => {
    if (el === sampleRate) {
      try { localStorage.setItem("humanlike-rate", sampleRate.value); } catch { /* private mode */ }
    }
    if (call?.online && !call.watching) send(call, {type: "settings", ...settings()});
  });
}
speed.addEventListener("input", () => { byId("speed-value").value = `${Number(speed.value).toFixed(2)}×`; });
function releaseFloor(c) {
  c.holdPlay = false;
  c.hearStop = false;
  c.pausePlay = false;
  c.work = false;
  clearAudio(c);
  mute.textContent = c.muted ? "取消靜音" : "靜音";
  mute.setAttribute("aria-pressed", String(!!c.muted));
  if (playbackBarVisible()) hideDownload();
}

halt.addEventListener("click", () => {
  const c = call;
  if (!c?.startedOnce || c.watching) return;
  flushPlayback(c);
  // Advance local turn so late websocket chunks from the old reply are ignored.
  c.turn = (c.turn || 0) + 1;
  state("ready");
  message("已停止回話，請再說一次。");
  send(c, {type: "halt"});
});
for (const [id, action] of [["plan-review", "review"], ["plan-execute", "execute"], ["plan-dismiss", "dismiss"]]) {
  byId(id).addEventListener("click", () => {
    if (!call?.online || call.watching || !call.planId) return;
    send(call, {type: "plan", action, id: call.planId});
  });
}
fillers.addEventListener("click", () => {
  const on = fillers.getAttribute("aria-pressed") !== "true";
  paintFillers(on);
  const c = call;
  if (!on && c) cancelCue(c);
  else if (on && c?.work && !c.sources.size && !c.cue) voiceCue(c, "waiting");
  if (c?.online && !c.watching) send(c, {type: "settings", ...settings()});
});
unstable.addEventListener("click", () => {
  const c = call;
  if (!c?.startedOnce || c.watching) return;
  releaseFloor(c);
  // Drop audio already on the way. The server also clears its queue before the new line.
  c.turn = (c.turn || 0) + 1;
  c.finished = false;
  c.work = false;
  state("ready");
  send(c, {type: "unstable"});
});
byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const c = call;
  const text = ask.value.trim();
  if (!c?.online || c.watching || !text) return;
  ask.value = "";
  send(c, {type: "text", text});
});
mute.addEventListener("click", () => {
  const c = call;
  if (!c?.startedOnce || c.watching) return;
  if (c.holdPlay) {
    c.hearStop = !c.hearStop;
    mute.setAttribute("aria-pressed", String(c.hearStop));
    mute.textContent = c.hearStop ? "暫停收音" : "說停止";
    message(c.hearStop
      ? "播放繼續。請說「請停止」、「請關掉音樂」、「請關掉」、please stop 或 please turn off the music。"
      : "播放中已暫停收音，不會送去思考。");
    send(c, {type: "mute", value: !c.hearStop});
    return;
  }
  c.muted = !c.muted;
  mute.setAttribute("aria-pressed", String(c.muted));
  mute.textContent = c.muted ? "取消靜音" : "靜音";
  if (c.muted) { c.work = false; clearAudio(c); }
  send(c, {type: "mute", value: c.muted});
});
function leavePtt(c) {
  if (!c) return;
  c.ptt = null;
  c.pttFrames = [];
  end.setAttribute("aria-label", "結束通話");
  end.classList.remove("ptt");
  delete stage.dataset.ptt;
  paintSession();
}

function armPtt(c) {
  if (!c?.startedOnce || c.watching || c.ending) return;
  c.ptt = "hold";
  c.pttFrames = [];
  flushPlayback(c);
  end.setAttribute("aria-label", "放開送出");
  end.classList.add("ptt");
  stage.dataset.ptt = "1";
  showHeard("按住說話");
  state(stage.dataset.state || "ready");
  send(c, {type: "ptt", phase: "down"});
}

function releasePtt(c) {
  if (!c || (c.ptt !== "hold" && c.ptt !== "record")) return;
  const frames = c.pttFrames || [];
  c.ptt = "sent";
  c.pttFrames = [];
  end.setAttribute("aria-label", "結束通話");
  end.classList.remove("ptt");
  flushPlayback(c);
  for (let i = 0; i < frames.length; i += 2) {
    const first = new Uint8Array(frames[i]);
    const second = frames[i + 1] ? new Uint8Array(frames[i + 1]) : null;
    const raw = new Uint8Array(first.length + (second ? second.length : 0));
    raw.set(first, 0);
    if (second) raw.set(second, first.length);
    let binary = "";
    for (let n = 0; n < raw.length; n++) binary += String.fromCharCode(raw[n]);
    send(c, {type: "ptt", phase: "chunk", audio: btoa(binary)});
  }
  send(c, {type: "ptt", phase: "up"});
  showHeard(frames.length ? "已送出，小廣同學思考中" : "已放開");
  paintSession();
}

let suppressEndClick = false;
function cancelHold() {
  const c = call;
  clearTimeout(c?.pttTimer);
  if (c && (c.ptt === "hold" || c.ptt === "record")) releasePtt(c);
}
end.addEventListener("pointerdown", (event) => {
  const c = call;
  if (!c?.startedOnce || c.watching || c.ending) return;
  if (event.button != null && event.button !== 0) return;
  suppressEndClick = false;
  try { end.setPointerCapture(event.pointerId); } catch { /* already released */ }
  c.pttTimer = setTimeout(() => {
    suppressEndClick = true;
    armPtt(c);
  }, 3000);
});
end.addEventListener("pointerup", cancelHold);
end.addEventListener("pointercancel", cancelHold);
end.addEventListener("contextmenu", (event) => event.preventDefault());
end.addEventListener("click", (event) => {
  if (suppressEndClick) {
    suppressEndClick = false;
    event.preventDefault();
    event.stopPropagation();
    return;
  }
  const c = call;
  if (!c?.startedOnce || c.watching || c.ending) return;
  c.ending = true;
  paintSession();
  flushPlayback(c);
  c.turn = (c.turn || 0) + 1;
  send(c, {type: "end"});
  // Leave after the server drops the saved memory. Don't wait if the socket is already gone.
  c.endTimer = setTimeout(() => { if (call === c) stop(c); }, 800);
});
function beginWatch() {
  if (call) return;
  const c = {
    muted: true, holdPlay: false, hearStop: false, pausePlay: false, turn: 0, rate: 0, next: 0, finished: false,
    waitState: "thinking", sources: new Set(), online: false, startedOnce: false, retries: 0,
    watching: true, textOnly: true,
    language: ["zh", "en", "yue", "nan"].includes(localStorage.getItem("humanlike-language"))
      ? localStorage.getItem("humanlike-language") : "zh", metrics: {}, dropped: 0, hasMic: false, hasSpeaker: false,
  };
  call = c;
  byId("start").disabled = true;
  state("connecting");
  connect(c);
}

window.addEventListener("pagehide", () => { if (call) stop(call); });
prepareOffline();
byId("start").disabled = false;
fetch("/api/health").then((response) => response.json()).then((data) => {
  if (data.busy && !call) beginWatch();
}).catch(() => {});

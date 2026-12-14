// All audio in this pack was synthesized on the Jetson, before the call.
let pack;
let loading;

export function prepareOffline() {
  if (pack) return Promise.resolve(pack);
  if (!loading) {
    loading = fetch("/offline-pack.json", {signal: AbortSignal.timeout(10000)})
      .then((response) => response.ok ? response.json() : null)
      .then((data) => pack = data?.rate && data.voices ? data : null)
      .catch(() => null)
      .finally(() => { loading = null; });
  }
  return loading;
}

export function cancelCue(c) {
  clearTimeout(c.cueTimer);
  if (!c.cue) return;
  c.cue.onended = null;
  try { c.cue.stop(); } catch {}
  c.cue.disconnect();
  c.cue = null;
}

export function cue(c, kind, prefs, ontext, onend = () => {}) {
  cancelCue(c);
  const choices = pack?.voices[prefs.voice]?.[prefs.language]?.[kind];
  if (!choices?.length || !c.audio || c.audio.state === "closed") {
    onend();
    return;
  }
  let clip = choices[Math.floor(Math.random() * choices.length)];
  if (choices.length > 1 && clip === c.lastCue) {
    clip = choices[(choices.indexOf(clip) + 1) % choices.length];
  }
  c.lastCue = clip;
  ontext(clip.text);
  if (c.audio.state !== "running") {
    onend();
    return;
  }
  const raw = atob(clip.pcm);
  const len = raw.length / 2;
  if (!len) {
    onend();
    return;
  }
  const buffer = c.audio.createBuffer(1, len, pack.rate);
  const samples = buffer.getChannelData(0);
  for (let i = 0; i < len; i++) {
    const word = raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8);
    samples[i] = (word < 32768 ? word : word - 65536) / 32768;
  }
  const node = c.audio.createBufferSource();
  node.buffer = buffer;
  node.playbackRate.value = prefs.speed;
  node.connect(c.audio.destination);
  c.cue = node;
  node.onended = () => {
    node.disconnect();
    if (c.cue === node) c.cue = null;
    onend();
  };
  node.start();
}

export function waitInterval() {
  return Math.random() < .4 ? 3000 : 11000 + Math.floor(Math.random() * 5000);
}

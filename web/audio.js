// Integrate fractional source samples when downsampling 44.1/48 kHz devices.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.remaining = this.ratio;
    this.sum = 0;
    this.frame = new Int16Array(512);
    this.offset = 0;
    this.energy = 0;
  }
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    for (const sample of channel) {
      let weight = 1;
      while (weight > 1e-8) {
        const n = Math.min(weight, this.remaining);
        this.sum += sample * n;
        this.remaining -= n;
        weight -= n;
        if (this.remaining < 1e-8) {
          const value = this.sum / this.ratio;
          this.frame[this.offset++] = Math.round(Math.max(-1, Math.min(1, value)) * 32767);
          this.energy += value * value;
          this.remaining = this.ratio;
          this.sum = 0;
          if (this.offset === this.frame.length) {
            const buffer = this.frame.buffer;
            this.port.postMessage({buffer, level: Math.sqrt(this.energy / 512)}, [buffer]);
            this.frame = new Int16Array(512);
            this.offset = 0;
            this.energy = 0;
          }
        }
      }
    }
    // Worklet outputs are left at zero to avoid playing the live mic.
    return true;
  }
}
registerProcessor("voice-capture", Capture);

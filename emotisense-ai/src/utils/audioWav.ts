/**
 * Encodes a mono Float32Array PCM signal [-1, 1] into a standard 16-bit RIFF/WAVE Blob.
 */
export function encodeMonoFloat32ToWavBlob(samples: Float32Array, sampleRate: number): Blob {
  const numChannels = 1;
  const bitsPerSample = 16;
  const bytesPerSample = bitsPerSample / 8;
  const dataSize = samples.length * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
  view.setUint16(32, numChannels * bytesPerSample, true);
  view.setUint16(34, bitsPerSample, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Converts any browser-decodable audio Blob (e.g. MediaRecorder WebM/Opus, MP3, OGG)
 * into a clean 16-bit mono WAV Blob using Web Audio API.
 * If the input is already a valid RIFF/WAVE file, returns it directly.
 */
export async function ensureWavBlob(input: Blob): Promise<Blob> {
  const headerSlice = await input.slice(0, 12).arrayBuffer();
  const headerBytes = new Uint8Array(headerSlice);
  const riff = String.fromCharCode(...headerBytes.slice(0, 4));
  const wave = String.fromCharCode(...headerBytes.slice(8, 12));
  if (riff === 'RIFF' && wave === 'WAVE') {
    return input;
  }

  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const arrayBuf = await input.arrayBuffer();
    const audioBuf = await ctx.decodeAudioData(arrayBuf.slice(0));
    const len = audioBuf.length;
    const mono = new Float32Array(len);
    const numCh = audioBuf.numberOfChannels;
    for (let ch = 0; ch < numCh; ch++) {
      const chData = audioBuf.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        mono[i] += chData[i] / numCh;
      }
    }
    return encodeMonoFloat32ToWavBlob(mono, audioBuf.sampleRate);
  } finally {
    await ctx.close();
  }
}

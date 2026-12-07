export interface DecodedWav {
  samples: Float32Array;
  sampleRate: number;
  channels: number;
  bitDepth: number;
  durationSec: number;
}

export class AudioValidationError extends Error {
  public readonly statusCode: number;
  constructor(message: string, statusCode = 400) {
    super(message);
    this.name = 'AudioValidationError';
    this.statusCode = statusCode;
  }
}

/**
 * Decodes RIFF/WAVE PCM or IEEE Float buffers into normalized mono Float32Array [-1, 1].
 * Supports 8-bit unsigned PCM, 16-bit signed PCM, 24-bit signed PCM, 32-bit signed PCM, and 32-bit IEEE float.
 */
export function decodeWavBuffer(buffer: Buffer): DecodedWav {
  if (!buffer || buffer.length < 44) {
    throw new AudioValidationError(
      'Invalid or corrupted WAV file: file is too small to contain a valid RIFF/WAVE header.'
    );
  }

  const riff = buffer.toString('ascii', 0, 4);
  const wave = buffer.toString('ascii', 8, 12);
  if (riff !== 'RIFF' || wave !== 'WAVE') {
    throw new AudioValidationError(
      'Unsupported audio format: expected a valid RIFF/WAVE (.wav) file.'
    );
  }

  let offset = 12;
  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buffer.length) {
    const chunkId = buffer.toString('ascii', offset, offset + 4);
    const chunkSize = buffer.readUInt32LE(offset + 4);
    const nextOffset = offset + 8 + chunkSize + (chunkSize % 2);

    if (chunkId === 'fmt ') {
      if (chunkSize < 16 || offset + 24 > buffer.length) {
        throw new AudioValidationError('Corrupted WAV header: incomplete fmt chunk.');
      }
      audioFormat = buffer.readUInt16LE(offset + 8);
      numChannels = buffer.readUInt16LE(offset + 10);
      sampleRate = buffer.readUInt32LE(offset + 12);
      bitsPerSample = buffer.readUInt16LE(offset + 22);
    } else if (chunkId === 'data') {
      dataOffset = offset + 8;
      dataSize = Math.min(chunkSize, buffer.length - dataOffset);
      break;
    }

    if (nextOffset <= offset) {
      break;
    }
    offset = nextOffset;
  }

  if (dataOffset < 0 || dataSize <= 0) {
    throw new AudioValidationError('Corrupted WAV file: missing or empty PCM data chunk.');
  }

  // audioFormat 1 = PCM, 3 = IEEE Float, 65534 = WAVE_FORMAT_EXTENSIBLE
  if (audioFormat !== 1 && audioFormat !== 3 && audioFormat !== 65534) {
    throw new AudioValidationError(
      `Unsupported WAV encoding (format code ${audioFormat}). Please provide uncompressed PCM or Float WAV audio.`
    );
  }

  if (numChannels < 1 || numChannels > 8) {
    throw new AudioValidationError(`Invalid channel count (${numChannels}) in WAV file.`);
  }

  if (sampleRate < 4000 || sampleRate > 192000) {
    throw new AudioValidationError(
      `Unsupported sample rate (${sampleRate} Hz). Expected between 4,000 Hz and 192,000 Hz.`
    );
  }

  const bytesPerSample = bitsPerSample / 8;
  if (![1, 2, 3, 4].includes(bytesPerSample)) {
    throw new AudioValidationError(`Unsupported WAV bit depth (${bitsPerSample}-bit).`);
  }

  const frameSize = bytesPerSample * numChannels;
  const numFrames = Math.floor(dataSize / frameSize);
  if (numFrames <= 0) {
    throw new AudioValidationError('WAV audio contains zero readable audio frames.');
  }

  const mono = new Float32Array(numFrames);

  for (let i = 0; i < numFrames; i++) {
    let channelSum = 0;
    const frameStart = dataOffset + i * frameSize;

    for (let ch = 0; ch < numChannels; ch++) {
      const samplePos = frameStart + ch * bytesPerSample;
      let val = 0;

      if (audioFormat === 3 && bitsPerSample === 32) {
        val = buffer.readFloatLE(samplePos);
      } else if (bitsPerSample === 8) {
        val = (buffer.readUInt8(samplePos) - 128) / 128;
      } else if (bitsPerSample === 16) {
        val = buffer.readInt16LE(samplePos) / 32768;
      } else if (bitsPerSample === 24) {
        const b0 = buffer[samplePos];
        const b1 = buffer[samplePos + 1];
        const b2 = buffer[samplePos + 2];
        let int24 = b0 | (b1 << 8) | (b2 << 16);
        if (int24 & 0x800000) int24 |= ~0xffffff;
        val = int24 / 8388608;
      } else if (bitsPerSample === 32) {
        val = buffer.readInt32LE(samplePos) / 2147483648;
      }

      if (!Number.isFinite(val)) val = 0;
      channelSum += Math.max(-1, Math.min(1, val));
    }

    mono[i] = channelSum / numChannels;
  }

  return {
    samples: mono,
    sampleRate,
    channels: numChannels,
    bitDepth: bitsPerSample,
    durationSec: numFrames / sampleRate,
  };
}

/**
 * Encodes a mono Float32Array [-1, 1] into a standard 16-bit PCM RIFF/WAVE Buffer.
 */
export function encodeWavBuffer(samples: Float32Array, sampleRate = 22050): Buffer {
  const numChannels = 1;
  const bitsPerSample = 16;
  const bytesPerSample = bitsPerSample / 8;
  const dataSize = samples.length * bytesPerSample;
  const buffer = Buffer.alloc(44 + dataSize);

  buffer.write('RIFF', 0, 4, 'ascii');
  buffer.writeUInt32LE(36 + dataSize, 4);
  buffer.write('WAVE', 8, 4, 'ascii');
  buffer.write('fmt ', 12, 4, 'ascii');
  buffer.writeUInt32LE(16, 16); // PCM fmt chunk length
  buffer.writeUInt16LE(1, 20); // PCM format
  buffer.writeUInt16LE(numChannels, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(sampleRate * numChannels * bytesPerSample, 28);
  buffer.writeUInt16LE(numChannels * bytesPerSample, 32);
  buffer.writeUInt16LE(bitsPerSample, 34);
  buffer.write('data', 36, 4, 'ascii');
  buffer.writeUInt32LE(dataSize, 40);

  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const int16 = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    buffer.writeInt16LE(int16, 44 + i * 2);
  }

  return buffer;
}

import { AudioValidationError, decodeWavBuffer } from './wav';

export const TARGET_SAMPLE_RATE = 22050;
export const TARGET_DURATION_SEC = 3.0;
export const TARGET_SAMPLES = Math.round(TARGET_SAMPLE_RATE * TARGET_DURATION_SEC);
export const MIN_DURATION_SEC = 0.25;
export const MAX_DURATION_SEC = 30.0;

export interface PreprocessedAudio {
  samples: Float32Array; // Fixed-length normalized mono at 22050 Hz
  rawTrimmedSamples: Float32Array;
  originalSampleRate: number;
  targetSampleRate: number;
  originalDurationSec: number;
  trimmedDurationSec: number;
  channels: number;
  bitDepth: number;
  estimatedSnrDb: number;
  silenceRatio: number;
  peakAmplitude: number;
}

/**
 * Linear interpolation resampling with lightweight low-pass anti-aliasing when downsampling.
 */
export function resampleAudio(
  input: Float32Array,
  fromRate: number,
  toRate: number
): Float32Array {
  if (fromRate === toRate) {
    return new Float32Array(input);
  }

  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(input.length / ratio));
  const output = new Float32Array(outLen);

  // Simple box pre-filter when downsampling by > 1.5x
  const windowHalf = ratio > 1.5 ? Math.floor(ratio / 2) : 0;

  for (let i = 0; i < outLen; i++) {
    const srcIdx = i * ratio;
    if (windowHalf > 0) {
      let sum = 0;
      let count = 0;
      const center = Math.round(srcIdx);
      for (let k = -windowHalf; k <= windowHalf; k++) {
        const idx = center + k;
        if (idx >= 0 && idx < input.length) {
          sum += input[idx];
          count++;
        }
      }
      output[i] = count > 0 ? sum / count : 0;
    } else {
      const idx0 = Math.floor(srcIdx);
      const idx1 = Math.min(input.length - 1, idx0 + 1);
      const frac = srcIdx - idx0;
      output[i] = input[idx0] * (1 - frac) + input[idx1] * frac;
    }
  }

  return output;
}

/**
 * Analyzes frame RMS energies to estimate silence ratio and signal-to-noise ratio (SNR in dB),
 * and trims leading/trailing near-silence while retaining a small natural pad.
 */
export function analyzeAndTrimSilence(
  samples: Float32Array,
  sampleRate: number
): {
  trimmed: Float32Array;
  silenceRatio: number;
  estimatedSnrDb: number;
} {
  const frameLen = Math.max(256, Math.round(sampleRate * 0.025)); // 25ms frames
  const numFrames = Math.max(1, Math.floor(samples.length / frameLen));
  const frameRms = new Float32Array(numFrames);

  let maxRms = 0;
  for (let f = 0; f < numFrames; f++) {
    let sumSq = 0;
    const start = f * frameLen;
    const end = Math.min(samples.length, start + frameLen);
    for (let i = start; i < end; i++) {
      sumSq += samples[i] * samples[i];
    }
    const rms = Math.sqrt(sumSq / Math.max(1, end - start));
    frameRms[f] = rms;
    if (rms > maxRms) maxRms = rms;
  }

  if (maxRms < 1e-5) {
    throw new AudioValidationError(
      'Audio appears completely silent. Please record or upload audible speech.'
    );
  }

  // Dynamic threshold at 8% of peak frame RMS (minimum 0.004)
  const silenceThreshold = Math.max(0.004, maxRms * 0.08);
  let silentFrames = 0;
  let firstActive = -1;
  let lastActive = -1;

  for (let f = 0; f < numFrames; f++) {
    if (frameRms[f] < silenceThreshold) {
      silentFrames++;
    } else {
      if (firstActive === -1) firstActive = f;
      lastActive = f;
    }
  }

  // Estimate noise floor from lower 15th percentile of frame RMS vs upper 90th percentile signal
  const sortedRms = Array.from(frameRms).sort((a, b) => a - b);
  const noiseFloor = Math.max(1e-5, sortedRms[Math.floor(sortedRms.length * 0.15)] ?? 1e-5);
  const signalLevel = Math.max(noiseFloor * 1.1, sortedRms[Math.floor(sortedRms.length * 0.9)] ?? maxRms);
  const estimatedSnrDb = Math.min(55, Math.max(0, 20 * Math.log10(signalLevel / noiseFloor)));

  const silenceRatio = silentFrames / numFrames;

  if (firstActive === -1 || lastActive === -1) {
    return { trimmed: samples, silenceRatio, estimatedSnrDb };
  }

  // Keep 2 frames (~50ms) margin on each end
  const startSample = Math.max(0, (firstActive - 2) * frameLen);
  const endSample = Math.min(samples.length, (lastActive + 3) * frameLen);
  const trimmed = samples.slice(startSample, endSample);

  return {
    trimmed: trimmed.length >= Math.round(sampleRate * 0.15) ? trimmed : samples,
    silenceRatio,
    estimatedSnrDb,
  };
}

/**
 * Full audio preprocessing pipeline:
 * 1. WAV decoding + mono mixdown
 * 2. Duration validation (0.25s .. 30s)
 * 3. Sample rate normalization (22,050 Hz)
 * 4. DC offset removal
 * 5. Silence & SNR analysis + endpoint trimming
 * 6. Peak amplitude normalization (-1 dBFS target = 0.89)
 * 7. Fixed-length padding / truncation to 3.0s (66,150 samples)
 */
export function preprocessWavBuffer(buffer: Buffer): PreprocessedAudio {
  const decoded = decodeWavBuffer(buffer);

  if (decoded.durationSec < MIN_DURATION_SEC) {
    throw new AudioValidationError(
      `Audio duration (${decoded.durationSec.toFixed(2)}s) is too short. Please provide at least ${MIN_DURATION_SEC}s of speech.`
    );
  }
  if (decoded.durationSec > MAX_DURATION_SEC) {
    throw new AudioValidationError(
      `Audio duration (${decoded.durationSec.toFixed(1)}s) exceeds the ${MAX_DURATION_SEC}s limit.`
    );
  }

  // Resample to 22,050 Hz
  const resampled = resampleAudio(decoded.samples, decoded.sampleRate, TARGET_SAMPLE_RATE);

  // Remove DC offset
  let mean = 0;
  for (let i = 0; i < resampled.length; i++) mean += resampled[i];
  mean /= resampled.length;
  for (let i = 0; i < resampled.length; i++) resampled[i] -= mean;

  // Silence detection, SNR estimation & trimming
  const { trimmed, silenceRatio, estimatedSnrDb } = analyzeAndTrimSilence(
    resampled,
    TARGET_SAMPLE_RATE
  );

  // Peak amplitude normalization to 0.89
  let peak = 0;
  for (let i = 0; i < trimmed.length; i++) {
    const abs = Math.abs(trimmed[i]);
    if (abs > peak) peak = abs;
  }

  const normalized = new Float32Array(trimmed.length);
  const gain = peak > 1e-6 ? 0.89 / peak : 1;
  for (let i = 0; i < trimmed.length; i++) {
    normalized[i] = trimmed[i] * gain;
  }

  // Fixed-length pad or center-crop to TARGET_SAMPLES (3.0s)
  const fixed = new Float32Array(TARGET_SAMPLES);
  if (normalized.length >= TARGET_SAMPLES) {
    const startOffset = Math.floor((normalized.length - TARGET_SAMPLES) / 2);
    fixed.set(normalized.subarray(startOffset, startOffset + TARGET_SAMPLES));
  } else {
    // Center-pad with zeros
    const padLeft = Math.floor((TARGET_SAMPLES - normalized.length) / 2);
    fixed.set(normalized, padLeft);
  }

  return {
    samples: fixed,
    rawTrimmedSamples: normalized,
    originalSampleRate: decoded.sampleRate,
    targetSampleRate: TARGET_SAMPLE_RATE,
    originalDurationSec: Number(decoded.durationSec.toFixed(3)),
    trimmedDurationSec: Number((trimmed.length / TARGET_SAMPLE_RATE).toFixed(3)),
    channels: decoded.channels,
    bitDepth: decoded.bitDepth,
    estimatedSnrDb: Number(estimatedSnrDb.toFixed(2)),
    silenceRatio: Number(silenceRatio.toFixed(3)),
    peakAmplitude: Number(peak.toFixed(4)),
  };
}

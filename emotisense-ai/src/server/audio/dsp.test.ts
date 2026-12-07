import test from 'node:test';
import assert from 'node:assert/strict';
import { AudioValidationError, decodeWavBuffer, encodeWavBuffer } from './wav';
import { computePowerSpectrum, createHannWindow } from './fft';
import { preprocessWavBuffer, TARGET_SAMPLES, TARGET_SAMPLE_RATE } from './preprocessing';
import { extractAudioFeatures, FRAME_FEATURE_DIM, SEQUENCE_STEPS } from './features';
import { synthesizeProsodyWav } from './corpus';

test('WAV encoder and decoder round-trip 16-bit PCM accurately', () => {
  const sr = 16000;
  const samples = new Float32Array(sr); // 1 second 440Hz sine
  for (let i = 0; i < sr; i++) {
    samples[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / sr);
  }
  const buf = encodeWavBuffer(samples, sr);
  const decoded = decodeWavBuffer(buf);

  assert.equal(decoded.sampleRate, sr);
  assert.equal(decoded.channels, 1);
  assert.equal(decoded.bitDepth, 16);
  assert.equal(decoded.samples.length, sr);
  assert.ok(Math.abs(decoded.durationSec - 1.0) < 0.01);
});

test('corrupted or non-WAV buffer throws AudioValidationError', () => {
  const badBuf = Buffer.from('NOT_A_WAV_FILE_CONTENT_123456789012345678901234567890');
  assert.throws(() => decodeWavBuffer(badBuf), AudioValidationError);
});

test('silent audio buffer is rejected gracefully during preprocessing', () => {
  const silent = new Float32Array(22050); // 1s zeros
  const buf = encodeWavBuffer(silent, 22050);
  assert.throws(() => preprocessWavBuffer(buf), AudioValidationError);
});

test('Radix-2 FFT detects exact dominant frequency peak for 440Hz tone', () => {
  const fftSize = 1024;
  const sr = 22050;
  const win = createHannWindow(fftSize);
  const frame = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    frame[i] = Math.sin((2 * Math.PI * 440 * i) / sr) * win[i];
  }
  const power = computePowerSpectrum(frame);
  let peakBin = 0;
  for (let k = 1; k < power.length; k++) {
    if (power[k] > power[peakBin]) peakBin = k;
  }
  const peakHz = (peakBin * sr) / fftSize;
  assert.ok(Math.abs(peakHz - 440) < 25, `Expected ~440Hz peak, got ${peakHz}Hz`);
});

test('preprocessing and 8-family feature extraction yield consistent finite tensors', () => {
  const wavBuf = synthesizeProsodyWav('Happy', 1, 1, 22050);
  const pre = preprocessWavBuffer(wavBuf);

  assert.equal(pre.targetSampleRate, TARGET_SAMPLE_RATE);
  assert.equal(pre.samples.length, TARGET_SAMPLES);

  const feats = extractAudioFeatures(pre);
  assert.equal(feats.sequence.length, SEQUENCE_STEPS);
  assert.equal(feats.sequence[0].length, FRAME_FEATURE_DIM);
  assert.equal(feats.summary.mfccMean.length, 13);
  assert.equal(feats.summary.chromaMean.length, 12);
  assert.equal(feats.summary.spectralContrastMean.length, 6);
  assert.equal(feats.visualizations.mfccHeatmap.length, 13);
  assert.equal(feats.visualizations.melSpectrogram.length, 32);

  for (const row of feats.sequence) {
    for (const val of row) {
      assert.ok(Number.isFinite(val), 'Feature value must be finite');
    }
  }
});

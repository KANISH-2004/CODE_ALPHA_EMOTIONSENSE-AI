import type { AudioVisualizations, FeatureSummary } from '../../shared/types';
import {
  computePowerSpectrum,
  createHannWindow,
  createMelFilterbank,
  dctII,
} from './fft';
import { PreprocessedAudio, TARGET_SAMPLE_RATE } from './preprocessing';

export const NUM_MFCC = 13;
export const NUM_MEL_BANDS = 40;
export const NUM_CHROMA = 12;
export const NUM_CONTRAST_BANDS = 6;
export const SEQUENCE_STEPS = 32; // Fixed temporal frame count for CNN / LSTM / CNN-LSTM
export const FRAME_FEATURE_DIM = NUM_MFCC + NUM_CHROMA + NUM_CONTRAST_BANDS + 5; // 13+12+6+5 = 36

const FFT_SIZE = 1024;
const HANN_WINDOW = createHannWindow(FFT_SIZE);
const MEL_FILTERS = createMelFilterbank(NUM_MEL_BANDS, FFT_SIZE, TARGET_SAMPLE_RATE, 50, 8000);

export interface ExtractedFeatureBundle {
  sequence: number[][]; // [SEQUENCE_STEPS][FRAME_FEATURE_DIM] = [32][36]
  summary: FeatureSummary;
  visualizations: AudioVisualizations;
}

/**
 * Extracts all 8 speech acoustic feature families consistently across training and inference:
 * 1. MFCC (13 coefficients)
 * 2. Mel Spectrogram (40 Mel bands -> 32 downsampled for heatmap)
 * 3. Chroma Features (12 pitch classes)
 * 4. Spectral Centroid (Hz)
 * 5. Spectral Rolloff (85% energy Hz)
 * 6. Zero Crossing Rate (ZCR)
 * 7. RMS Energy
 * 8. Spectral Contrast (6 octave sub-bands)
 */
export function extractAudioFeatures(preprocessed: PreprocessedAudio): ExtractedFeatureBundle {
  const { samples, targetSampleRate, estimatedSnrDb, silenceRatio } = preprocessed;
  const totalLen = samples.length;
  const maxStart = Math.max(0, totalLen - FFT_SIZE);
  const hop = maxStart / Math.max(1, SEQUENCE_STEPS - 1);

  const sequence: number[][] = [];
  const mfccFrames: number[][] = []; // [SEQUENCE_STEPS][13]
  const melFrames: number[][] = []; // [SEQUENCE_STEPS][32]
  const energyContour: { timeSec: number; rms: number; zcr: number }[] = [];

  const mfccAccum = new Float64Array(NUM_MFCC);
  const chromaAccum = new Float64Array(NUM_CHROMA);
  const contrastAccum = new Float64Array(NUM_CONTRAST_BANDS);
  let centroidAccum = 0;
  let rolloffAccum = 0;
  let zcrAccum = 0;
  let rmsAccum = 0;

  const numBins = FFT_SIZE / 2 + 1;
  const binHz = targetSampleRate / FFT_SIZE;

  // Precompute octave band boundaries for Spectral Contrast (6 bands from 100Hz to 6400Hz)
  const contrastEdgesHz = [100, 200, 400, 800, 1600, 3200, 6400];

  const windowed = new Float32Array(FFT_SIZE);

  for (let t = 0; t < SEQUENCE_STEPS; t++) {
    const start = Math.min(maxStart, Math.round(t * hop));

    // RMS Energy + Zero Crossing Rate + Hann windowing
    let sumSq = 0;
    let zeroCrossings = 0;
    let prev = samples[start] ?? 0;

    for (let i = 0; i < FFT_SIZE; i++) {
      const s = samples[start + i] ?? 0;
      sumSq += s * s;
      if (i > 0 && ((s >= 0 && prev < 0) || (s < 0 && prev >= 0))) {
        zeroCrossings++;
      }
      prev = s;
      windowed[i] = s * HANN_WINDOW[i];
    }

    const rms = Math.sqrt(sumSq / FFT_SIZE);
    const zcr = zeroCrossings / (FFT_SIZE - 1);

    // Power Spectrum via Radix-2 FFT
    const power = computePowerSpectrum(windowed);

    // Spectral Centroid, Bandwidth & Rolloff (85%)
    let magSum = 0;
    let weightedFreqSum = 0;
    let totalPower = 0;
    for (let k = 1; k < numBins; k++) {
      const p = power[k];
      const mag = Math.sqrt(p);
      const freq = k * binHz;
      magSum += mag;
      weightedFreqSum += freq * mag;
      totalPower += p;
    }

    const centroidHz = magSum > 1e-9 ? weightedFreqSum / magSum : 0;

    // Spectral bandwidth
    let bwAccum = 0;
    for (let k = 1; k < numBins; k++) {
      const mag = Math.sqrt(power[k]);
      const diff = k * binHz - centroidHz;
      bwAccum += mag * diff * diff;
    }
    const bandwidthHz = magSum > 1e-9 ? Math.sqrt(bwAccum / magSum) : 0;

    // Spectral Rolloff (85% cumulative power)
    const rolloffTarget = totalPower * 0.85;
    let cumPower = 0;
    let rolloffHz = 0;
    for (let k = 1; k < numBins; k++) {
      cumPower += power[k];
      if (cumPower >= rolloffTarget) {
        rolloffHz = k * binHz;
        break;
      }
    }

    // 40-band Mel energies -> Log Mel -> 13 MFCCs via DCT-II
    const logMel = new Float32Array(NUM_MEL_BANDS);
    for (let m = 0; m < NUM_MEL_BANDS; m++) {
      const filt = MEL_FILTERS[m];
      let e = 0;
      for (let k = 0; k < numBins; k++) {
        if (filt[k] > 0) e += filt[k] * power[k];
      }
      logMel[m] = Math.log(Math.max(e, 1e-10));
    }
    const mfcc = dctII(logMel, NUM_MFCC);

    // 12-bin Chroma features (mapped to musical pitch classes A4=440Hz)
    const chroma = new Float32Array(NUM_CHROMA);
    for (let k = 2; k < numBins; k++) {
      const freq = k * binHz;
      if (freq < 65 || freq > 4200) continue;
      const midi = 69 + 12 * Math.log2(freq / 440);
      const pitchClass = ((Math.round(midi) % 12) + 12) % 12;
      chroma[pitchClass] += Math.sqrt(power[k]);
    }
    let chromaNorm = 0;
    for (let c = 0; c < NUM_CHROMA; c++) chromaNorm += chroma[c] * chroma[c];
    chromaNorm = Math.sqrt(chromaNorm) + 1e-8;
    for (let c = 0; c < NUM_CHROMA; c++) chroma[c] /= chromaNorm;

    // 6-band Spectral Contrast (peak vs valley dB in each octave sub-band)
    const contrast = new Float32Array(NUM_CONTRAST_BANDS);
    for (let b = 0; b < NUM_CONTRAST_BANDS; b++) {
      const kStart = Math.max(1, Math.floor(contrastEdgesHz[b] / binHz));
      const kEnd = Math.min(numBins - 1, Math.ceil(contrastEdgesHz[b + 1] / binHz));
      const bandVals: number[] = [];
      for (let k = kStart; k <= kEnd; k++) {
        bandVals.push(Math.sqrt(power[k]));
      }
      if (bandVals.length > 0) {
        bandVals.sort((a, bVal) => a - bVal);
        const q = Math.max(1, Math.floor(bandVals.length * 0.2));
        let valley = 0;
        let peak = 0;
        for (let i = 0; i < q; i++) {
          valley += bandVals[i];
          peak += bandVals[bandVals.length - 1 - i];
        }
        valley /= q;
        peak /= q;
        contrast[b] = 10 * Math.log10((peak + 1e-7) / (valley + 1e-7));
      }
    }

    // Build fixed 36-dim feature vector for this temporal step
    const frameVec: number[] = [];
    for (let i = 0; i < NUM_MFCC; i++) {
      frameVec.push(mfcc[i]);
      mfccAccum[i] += mfcc[i];
    }
    for (let i = 0; i < NUM_CHROMA; i++) {
      frameVec.push(chroma[i]);
      chromaAccum[i] += chroma[i];
    }
    for (let i = 0; i < NUM_CONTRAST_BANDS; i++) {
      frameVec.push(contrast[i]);
      contrastAccum[i] += contrast[i];
    }
    // 5 scalar spectral/energy descriptors scaled cleanly
    frameVec.push(centroidHz / 4000);
    frameVec.push(rolloffHz / 8000);
    frameVec.push(bandwidthHz / 4000);
    frameVec.push(zcr * 10);
    frameVec.push(rms * 5);

    sequence.push(frameVec);

    // Accumulate summaries
    centroidAccum += centroidHz;
    rolloffAccum += rolloffHz;
    zcrAccum += zcr;
    rmsAccum += rms;

    // Visualization slices
    mfccFrames.push(Array.from(mfcc, (v) => Number(v.toFixed(3))));
    // Pick 32 evenly spaced Mel bands for compact heatmap rendering
    const melSlice: number[] = [];
    for (let mb = 0; mb < 32; mb++) {
      const idx = Math.min(NUM_MEL_BANDS - 1, Math.floor((mb / 32) * NUM_MEL_BANDS));
      melSlice.push(Number((logMel[idx] * 4.3429).toFixed(2))); // dB scale
    }
    melFrames.push(melSlice);

    energyContour.push({
      timeSec: Number(((start / targetSampleRate)).toFixed(2)),
      rms: Number(rms.toFixed(4)),
      zcr: Number(zcr.toFixed(4)),
    });
  }

  // Transpose MFCC & Mel matrices to [coeff/band][frame] for standard heatmap layout
  const mfccHeatmap: number[][] = Array.from({ length: NUM_MFCC }, (_, c) =>
    mfccFrames.map((frame) => frame[c])
  );
  const melSpectrogram: number[][] = Array.from({ length: 32 }, (_, b) =>
    melFrames.map((frame) => frame[b])
  );

  // Downsample waveform to 220 peak-preserving points
  const waveformPoints = 220;
  const waveform: number[] = [];
  const blockSize = Math.max(1, Math.floor(samples.length / waveformPoints));
  for (let i = 0; i < waveformPoints; i++) {
    const sStart = i * blockSize;
    let peakSigned = 0;
    for (let j = 0; j < blockSize && sStart + j < samples.length; j++) {
      const val = samples[sStart + j];
      if (Math.abs(val) > Math.abs(peakSigned)) peakSigned = val;
    }
    waveform.push(Number(peakSigned.toFixed(4)));
  }

  const summary: FeatureSummary = {
    mfccMean: Array.from(mfccAccum, (v) => Number((v / SEQUENCE_STEPS).toFixed(3))),
    chromaMean: Array.from(chromaAccum, (v) => Number((v / SEQUENCE_STEPS).toFixed(3))),
    spectralCentroidHz: Number((centroidAccum / SEQUENCE_STEPS).toFixed(1)),
    spectralRolloffHz: Number((rolloffAccum / SEQUENCE_STEPS).toFixed(1)),
    zeroCrossingRate: Number((zcrAccum / SEQUENCE_STEPS).toFixed(4)),
    rmsEnergy: Number((rmsAccum / SEQUENCE_STEPS).toFixed(4)),
    spectralContrastMean: Array.from(contrastAccum, (v) => Number((v / SEQUENCE_STEPS).toFixed(2))),
    estimatedSnrDb,
    silenceRatio,
  };

  return {
    sequence,
    summary,
    visualizations: {
      waveform,
      mfccHeatmap,
      melSpectrogram,
      energyContour,
    },
  };
}

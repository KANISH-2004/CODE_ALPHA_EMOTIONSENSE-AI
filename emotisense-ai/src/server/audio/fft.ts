/**
 * Pure TypeScript Digital Signal Processing primitives:
 * - Radix-2 Cooley-Tukey FFT
 * - Hann Windowing
 * - Mel-scale Filterbank
 * - Type-II Discrete Cosine Transform (DCT-II) for MFCC computation
 */

export function createHannWindow(size: number): Float32Array {
  const win = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (size - 1)));
  }
  return win;
}

/**
 * Computes in-place Radix-2 Cooley-Tukey FFT for real+imag arrays of length N (power of 2).
 */
export function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  // Butterfly stages
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const angle = (-2 * Math.PI) / len;
    const wLenRe = Math.cos(angle);
    const wLenIm = Math.sin(angle);

    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;

        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;

        const nextWRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextWRe;
      }
    }
  }
}

/**
 * Returns the one-sided power spectrum (length fftSize/2 + 1) of a real windowed frame.
 */
export function computePowerSpectrum(frame: Float32Array): Float32Array {
  const n = frame.length;
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  re.set(frame);
  fftRadix2(re, im);

  const bins = n / 2 + 1;
  const power = new Float32Array(bins);
  for (let k = 0; k < bins; k++) {
    power[k] = (re[k] * re[k] + im[k] * im[k]) / n;
  }
  return power;
}

export function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

export function melToHz(mel: number): number {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

/**
 * Builds triangular Mel filterbank weights of shape [numFilters][fftSize/2 + 1].
 */
export function createMelFilterbank(
  numFilters: number,
  fftSize: number,
  sampleRate: number,
  fMin = 50,
  fMax?: number
): Float32Array[] {
  const maxFreq = fMax ?? sampleRate / 2;
  const melMin = hzToMel(fMin);
  const melMax = hzToMel(maxFreq);
  const numBins = fftSize / 2 + 1;

  const melPoints = new Float32Array(numFilters + 2);
  for (let i = 0; i < numFilters + 2; i++) {
    melPoints[i] = melMin + (i / (numFilters + 1)) * (melMax - melMin);
  }

  const binIndices = new Int32Array(numFilters + 2);
  for (let i = 0; i < numFilters + 2; i++) {
    const hz = melToHz(melPoints[i]);
    binIndices[i] = Math.min(numBins - 1, Math.max(0, Math.floor(((fftSize + 1) * hz) / sampleRate)));
  }

  const filters: Float32Array[] = [];
  for (let m = 1; m <= numFilters; m++) {
    const filter = new Float32Array(numBins);
    const left = binIndices[m - 1];
    const center = Math.max(left + 1, binIndices[m]);
    const right = Math.max(center + 1, binIndices[m + 1]);

    for (let k = left; k < center && k < numBins; k++) {
      filter[k] = (k - left) / Math.max(1, center - left);
    }
    for (let k = center; k <= right && k < numBins; k++) {
      filter[k] = Math.max(0, (right - k) / Math.max(1, right - center));
    }
    filters.push(filter);
  }

  return filters;
}

/**
 * Type-II DCT with orthonormal scaling to convert log Mel band energies into MFCC coefficients.
 */
export function dctII(input: Float32Array, numCoeffs: number): Float32Array {
  const n = input.length;
  const out = new Float32Array(numCoeffs);
  const scale0 = Math.sqrt(1 / n);
  const scaleK = Math.sqrt(2 / n);

  for (let k = 0; k < numCoeffs; k++) {
    let sum = 0;
    const factor = (Math.PI * k) / n;
    for (let i = 0; i < n; i++) {
      sum += input[i] * Math.cos(factor * (i + 0.5));
    }
    out[k] = sum * (k === 0 ? scale0 : scaleK);
  }
  return out;
}

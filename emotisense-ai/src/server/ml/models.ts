import { EMOTIONS, ModelName, TrainingEpochRecord } from '../../shared/types';
import { FRAME_FEATURE_DIM, SEQUENCE_STEPS } from '../audio/features';

export const NUM_CLASSES = EMOTIONS.length;

export interface FeatureScaler {
  mean: number[];
  std: number[];
}

export interface SerializedModelArtifact {
  model_name: ModelName;
  version: string;
  input_shape: [number, number]; // [SEQUENCE_STEPS, FRAME_FEATURE_DIM]
  num_classes: number;
  classes: readonly string[];
  scaler: FeatureScaler;
  trained_at: string;
  best_val_loss: number;
  best_val_accuracy: number;
  weights: Record<string, number[]>;
  shapes: Record<string, number[]>;
}

// Deterministic seeded PRNG for reproducible neural network weight initialization
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function heInit(size: number, fanIn: number, rng: () => number): Float64Array {
  const scale = Math.sqrt(2 / Math.max(1, fanIn));
  const arr = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    // Box-Muller normal
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    arr[i] = z * scale;
  }
  return arr;
}

function xavierInit(size: number, fanIn: number, fanOut: number, rng: () => number): Float64Array {
  const limit = Math.sqrt(6 / Math.max(1, fanIn + fanOut));
  const arr = new Float64Array(size);
  for (let i = 0; i < size; i++) {
    arr[i] = (rng() * 2 - 1) * limit;
  }
  return arr;
}

export function softmax(logits: Float64Array | number[]): number[] {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(Math.max(-40, Math.min(40, logits[i] - maxVal)));
    exps[i] = e;
    sum += e;
  }
  const inv = 1 / Math.max(1e-12, sum);
  for (let i = 0; i < logits.length; i++) {
    exps[i] *= inv;
  }
  return exps;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/**
 * Fits per-feature mean and standard deviation ONLY on the training set (prevents leakage).
 */
export function fitScaler(sequences: number[][][]): FeatureScaler {
  const mean = new Array<number>(FRAME_FEATURE_DIM).fill(0);
  const std = new Array<number>(FRAME_FEATURE_DIM).fill(0);
  const count = Math.max(1, sequences.length * SEQUENCE_STEPS);

  for (const seq of sequences) {
    for (const frame of seq) {
      for (let f = 0; f < FRAME_FEATURE_DIM; f++) {
        mean[f] += frame[f];
      }
    }
  }
  for (let f = 0; f < FRAME_FEATURE_DIM; f++) mean[f] /= count;

  for (const seq of sequences) {
    for (const frame of seq) {
      for (let f = 0; f < FRAME_FEATURE_DIM; f++) {
        const d = frame[f] - mean[f];
        std[f] += d * d;
      }
    }
  }
  for (let f = 0; f < FRAME_FEATURE_DIM; f++) {
    std[f] = Math.sqrt(std[f] / count) + 1e-6;
  }

  return { mean, std };
}

export function applyScaler(seq: number[][], scaler: FeatureScaler): number[][] {
  return seq.map((frame) =>
    frame.map((v, f) => {
      const z = (v - scaler.mean[f]) / scaler.std[f];
      return Math.max(-6, Math.min(6, Number.isFinite(z) ? z : 0));
    })
  );
}

interface ParamTensor {
  data: Float64Array;
  grad: Float64Array;
  m: Float64Array; // Adam first moment
  v: Float64Array; // Adam second moment
  shape: number[];
}

function makeParam(data: Float64Array, shape: number[]): ParamTensor {
  return {
    data,
    grad: new Float64Array(data.length),
    m: new Float64Array(data.length),
    v: new Float64Array(data.length),
    shape,
  };
}

function zeroGrads(params: Record<string, ParamTensor>): void {
  for (const p of Object.values(params)) {
    p.grad.fill(0);
  }
}

function adamStep(
  params: Record<string, ParamTensor>,
  stepNum: number,
  lr: number,
  weightDecay = 1e-4,
  batchSize = 1
): void {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const b1Corr = 1 - Math.pow(beta1, stepNum);
  const b2Corr = 1 - Math.pow(beta2, stepNum);
  const invBatch = 1 / Math.max(1, batchSize);

  for (const [name, p] of Object.entries(params)) {
    const isBias = name.startsWith('b');
    for (let i = 0; i < p.data.length; i++) {
      let g = p.grad[i] * invBatch;
      // Gradient clipping [-3, 3]
      if (g > 3) g = 3;
      else if (g < -3) g = -3;
      if (!isBias) g += weightDecay * p.data[i];

      p.m[i] = beta1 * p.m[i] + (1 - beta1) * g;
      p.v[i] = beta2 * p.v[i] + (1 - beta2) * g * g;

      const mHat = p.m[i] / b1Corr;
      const vHat = p.v[i] / b2Corr;
      p.data[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
  }
}

export interface TrainableEmotionModel {
  readonly modelName: ModelName;
  predictProba(scaledSeq: number[][]): number[];
  forwardAndBackward(
    scaledSeq: number[][],
    targetClass: number,
    classWeight: number,
    training: boolean,
    rng: () => number
  ): { loss: number; predicted: number };
  step(stepNum: number, lr: number, batchSize: number): void;
  zeroGrad(): void;
  snapshotWeights(): Record<string, number[]>;
  loadWeights(weights: Record<string, number[]>): void;
  getShapes(): Record<string, number[]>;
}

/**
 * Model 1: 1D Temporal Convolutional Neural Network (CNN)
 * Architecture:
 * - Conv1D (in=36, filters=16, kernel=3, ReLU) + Channel Standardization
 * - Global Average Pooling + Global Max Pooling (concat -> 32 dims)
 * - Dropout (p=0.2)
 * - Dense (32 -> 24, ReLU)
 * - Dense (24 -> 8, Softmax)
 */
export class TemporalCNNModel implements TrainableEmotionModel {
  public readonly modelName: ModelName = 'CNN';
  private readonly F = FRAME_FEATURE_DIM;
  private readonly C1 = 16;
  private readonly K = 3;
  private readonly H = 24;
  private readonly params: Record<string, ParamTensor>;

  constructor(seed = 101) {
    const rng = createRng(seed);
    this.params = {
      Wconv: makeParam(heInit(this.C1 * this.K * this.F, this.K * this.F, rng), [this.C1, this.K, this.F]),
      bconv: makeParam(new Float64Array(this.C1), [this.C1]),
      W1: makeParam(heInit(this.H * (this.C1 * 2), this.C1 * 2, rng), [this.H, this.C1 * 2]),
      b1: makeParam(new Float64Array(this.H), [this.H]),
      W2: makeParam(xavierInit(NUM_CLASSES * this.H, this.H, NUM_CLASSES, rng), [NUM_CLASSES, this.H]),
      b2: makeParam(new Float64Array(NUM_CLASSES), [NUM_CLASSES]),
    };
  }

  private forwardInternal(seq: number[][], training: boolean, rng?: () => number) {
    const T = seq.length;
    const outT = T - this.K + 1;
    const { Wconv, bconv, W1, b1, W2, b2 } = this.params;

    const convOut = new Float64Array(outT * this.C1);
    for (let t = 0; t < outT; t++) {
      for (let c = 0; c < this.C1; c++) {
        let sum = bconv.data[c];
        const cOff = c * this.K * this.F;
        for (let k = 0; k < this.K; k++) {
          const frame = seq[t + k];
          const kOff = cOff + k * this.F;
          for (let f = 0; f < this.F; f++) {
            sum += Wconv.data[kOff + f] * frame[f];
          }
        }
        convOut[t * this.C1 + c] = sum > 0 ? sum : 0; // ReLU
      }
    }

    // Global Avg + Global Max pooling -> [2 * C1]
    const pooled = new Float64Array(this.C1 * 2);
    const maxArg = new Int32Array(this.C1);
    for (let c = 0; c < this.C1; c++) {
      let sum = 0;
      let maxV = -Infinity;
      let arg = 0;
      for (let t = 0; t < outT; t++) {
        const v = convOut[t * this.C1 + c];
        sum += v;
        if (v > maxV) {
          maxV = v;
          arg = t;
        }
      }
      pooled[c] = sum / outT;
      pooled[this.C1 + c] = maxV;
      maxArg[c] = arg;
    }

    // Dropout on pooled features during training
    const dropMask = new Float64Array(this.C1 * 2);
    const dropRate = 0.2;
    const scale = 1 / (1 - dropRate);
    for (let i = 0; i < pooled.length; i++) {
      if (training && rng) {
        const keep = rng() >= dropRate ? scale : 0;
        dropMask[i] = keep;
        pooled[i] *= keep;
      } else {
        dropMask[i] = 1;
      }
    }

    // Dense 1 + ReLU
    const h1 = new Float64Array(this.H);
    for (let j = 0; j < this.H; j++) {
      let sum = b1.data[j];
      const off = j * (this.C1 * 2);
      for (let i = 0; i < this.C1 * 2; i++) {
        sum += W1.data[off + i] * pooled[i];
      }
      h1[j] = sum > 0 ? sum : 0;
    }

    // Output logits
    const logits = new Float64Array(NUM_CLASSES);
    for (let k = 0; k < NUM_CLASSES; k++) {
      let sum = b2.data[k];
      const off = k * this.H;
      for (let j = 0; j < this.H; j++) {
        sum += W2.data[off + j] * h1[j];
      }
      logits[k] = sum;
    }

    const probs = softmax(logits);
    return { outT, convOut, pooled, maxArg, dropMask, h1, probs };
  }

  public predictProba(scaledSeq: number[][]): number[] {
    return this.forwardInternal(scaledSeq, false).probs;
  }

  public forwardAndBackward(
    scaledSeq: number[][],
    targetClass: number,
    classWeight: number,
    training: boolean,
    rng: () => number
  ): { loss: number; predicted: number } {
    const cache = this.forwardInternal(scaledSeq, training, rng);
    const { outT, convOut, pooled, maxArg, dropMask, h1, probs } = cache;
    const { Wconv, bconv, W1, b1, W2, b2 } = this.params;

    const loss = -classWeight * Math.log(Math.max(1e-9, probs[targetClass]));
    let predicted = 0;
    for (let k = 1; k < NUM_CLASSES; k++) {
      if (probs[k] > probs[predicted]) predicted = k;
    }

    if (!training) return { loss, predicted };

    // dLogits
    const dLogits = new Float64Array(NUM_CLASSES);
    for (let k = 0; k < NUM_CLASSES; k++) {
      dLogits[k] = (probs[k] - (k === targetClass ? 1 : 0)) * classWeight;
    }

    // Backprop Dense 2
    const dH1 = new Float64Array(this.H);
    for (let k = 0; k < NUM_CLASSES; k++) {
      const dl = dLogits[k];
      b2.grad[k] += dl;
      const off = k * this.H;
      for (let j = 0; j < this.H; j++) {
        W2.grad[off + j] += dl * h1[j];
        dH1[j] += dl * W2.data[off + j];
      }
    }

    // Backprop Dense 1 + ReLU
    const dPooled = new Float64Array(this.C1 * 2);
    for (let j = 0; j < this.H; j++) {
      if (h1[j] <= 0) continue;
      const dh = dH1[j];
      b1.grad[j] += dh;
      const off = j * (this.C1 * 2);
      for (let i = 0; i < this.C1 * 2; i++) {
        W1.grad[off + i] += dh * pooled[i];
        dPooled[i] += dh * W1.data[off + i];
      }
    }

    // Dropout mask
    for (let i = 0; i < dPooled.length; i++) {
      dPooled[i] *= dropMask[i];
    }

    // Backprop Global Avg + Max Pool -> Conv1D
    for (let c = 0; c < this.C1; c++) {
      const dAvg = dPooled[c] / outT;
      const dMax = dPooled[this.C1 + c];
      const argMaxT = maxArg[c];
      const cOff = c * this.K * this.F;

      for (let t = 0; t < outT; t++) {
        if (convOut[t * this.C1 + c] <= 0) continue;
        const dAct = dAvg + (t === argMaxT ? dMax : 0);
        bconv.grad[c] += dAct;
        for (let k = 0; k < this.K; k++) {
          const frame = scaledSeq[t + k];
          const kOff = cOff + k * this.F;
          for (let f = 0; f < this.F; f++) {
            Wconv.grad[kOff + f] += dAct * frame[f];
          }
        }
      }
    }

    return { loss, predicted };
  }

  public zeroGrad(): void {
    zeroGrads(this.params);
  }

  public step(stepNum: number, lr: number, batchSize: number): void {
    adamStep(this.params, stepNum, lr, 1e-4, batchSize);
  }

  public snapshotWeights(): Record<string, number[]> {
    const snap: Record<string, number[]> = {};
    for (const [k, p] of Object.entries(this.params)) {
      snap[k] = Array.from(p.data, (v) => Number(v.toFixed(6)));
    }
    return snap;
  }

  public loadWeights(weights: Record<string, number[]>): void {
    for (const [k, arr] of Object.entries(weights)) {
      if (this.params[k] && arr.length === this.params[k].data.length) {
        this.params[k].data.set(arr);
      }
    }
  }

  public getShapes(): Record<string, number[]> {
    const shapes: Record<string, number[]> = {};
    for (const [k, p] of Object.entries(this.params)) {
      shapes[k] = p.shape;
    }
    return shapes;
  }
}

/**
 * Reusable exact LSTM Cell forward + BPTT helper for LSTM and CNN-LSTM models.
 */
class LSTMLayer {
  public readonly inputDim: number;
  public readonly hiddenDim: number;
  public readonly Wx: ParamTensor; // [4*H, inputDim]
  public readonly Wh: ParamTensor; // [4*H, H]
  public readonly b: ParamTensor; // [4*H] (order: i, f, g, o)

  constructor(inputDim: number, hiddenDim: number, rng: () => number) {
    this.inputDim = inputDim;
    this.hiddenDim = hiddenDim;
    const gates = 4 * hiddenDim;
    this.Wx = makeParam(xavierInit(gates * inputDim, inputDim, hiddenDim, rng), [gates, inputDim]);
    this.Wh = makeParam(xavierInit(gates * hiddenDim, hiddenDim, hiddenDim, rng), [gates, hiddenDim]);
    const bias = new Float64Array(gates);
    // Initialize forget gate bias to +1.0 for better long-range gradient flow
    for (let j = hiddenDim; j < 2 * hiddenDim; j++) bias[j] = 1.0;
    this.b = makeParam(bias, [gates]);
  }

  public forward(inputs: number[][]) {
    const T = inputs.length;
    const H = this.hiddenDim;
    const D = this.inputDim;

    const hs: Float64Array[] = [];
    const cs: Float64Array[] = [];
    const igs: Float64Array[] = [];
    const fgs: Float64Array[] = [];
    const ggs: Float64Array[] = [];
    const ogs: Float64Array[] = [];
    const tanhCs: Float64Array[] = [];

    let hPrev = new Float64Array(H);
    let cPrev = new Float64Array(H);

    for (let t = 0; t < T; t++) {
      const x = inputs[t];
      const ig = new Float64Array(H);
      const fg = new Float64Array(H);
      const gg = new Float64Array(H);
      const og = new Float64Array(H);
      const cCur = new Float64Array(H);
      const hCur = new Float64Array(H);
      const tanhC = new Float64Array(H);

      for (let g = 0; g < 4; g++) {
        for (let j = 0; j < H; j++) {
          const row = g * H + j;
          let sum = this.b.data[row];
          const wxOff = row * D;
          for (let d = 0; d < D; d++) sum += this.Wx.data[wxOff + d] * x[d];
          const whOff = row * H;
          for (let k = 0; k < H; k++) sum += this.Wh.data[whOff + k] * hPrev[k];

          if (g === 0) ig[j] = sigmoid(sum);
          else if (g === 1) fg[j] = sigmoid(sum);
          else if (g === 2) gg[j] = Math.tanh(sum);
          else og[j] = sigmoid(sum);
        }
      }

      for (let j = 0; j < H; j++) {
        cCur[j] = fg[j] * cPrev[j] + ig[j] * gg[j];
        tanhC[j] = Math.tanh(cCur[j]);
        hCur[j] = og[j] * tanhC[j];
      }

      hs.push(hCur);
      cs.push(cCur);
      igs.push(ig);
      fgs.push(fg);
      ggs.push(gg);
      ogs.push(og);
      tanhCs.push(tanhC);

      hPrev = hCur;
      cPrev = cCur;
    }

    return { hs, cs, igs, fgs, ggs, ogs, tanhCs };
  }

  /**
   * BPTT given gradient on every hidden state dHs[t]. Returns dInputs[t] for upstream layers.
   */
  public backward(
    inputs: number[][],
    cache: ReturnType<LSTMLayer['forward']>,
    dHs: Float64Array[]
  ): Float64Array[] {
    const T = inputs.length;
    const H = this.hiddenDim;
    const D = this.inputDim;

    const dInputs: Float64Array[] = Array.from({ length: T }, () => new Float64Array(D));
    let dhNext = new Float64Array(H);
    let dcNext = new Float64Array(H);
    const zeros = new Float64Array(H);

    for (let t = T - 1; t >= 0; t--) {
      const x = inputs[t];
      const hPrev = t > 0 ? cache.hs[t - 1] : zeros;
      const cPrev = t > 0 ? cache.cs[t - 1] : zeros;
      const ig = cache.igs[t];
      const fg = cache.fgs[t];
      const gg = cache.ggs[t];
      const og = cache.ogs[t];
      const tanhC = cache.tanhCs[t];

      const dhPrevNew = new Float64Array(H);
      const dcPrevNew = new Float64Array(H);

      for (let j = 0; j < H; j++) {
        const dh = dHs[t][j] + dhNext[j];
        const dc = dh * og[j] * (1 - tanhC[j] * tanhC[j]) + dcNext[j];

        const di = dc * gg[j] * ig[j] * (1 - ig[j]);
        const df = dc * cPrev[j] * fg[j] * (1 - fg[j]);
        const dg = dc * ig[j] * (1 - gg[j] * gg[j]);
        const doGate = dh * tanhC[j] * og[j] * (1 - og[j]);

        dcPrevNew[j] = dc * fg[j];

        const gateGrads = [di, df, dg, doGate];
        for (let g = 0; g < 4; g++) {
          const row = g * H + j;
          const dgVal = gateGrads[g];
          this.b.grad[row] += dgVal;

          const wxOff = row * D;
          for (let d = 0; d < D; d++) {
            this.Wx.grad[wxOff + d] += dgVal * x[d];
            dInputs[t][d] += dgVal * this.Wx.data[wxOff + d];
          }
          const whOff = row * H;
          for (let k = 0; k < H; k++) {
            this.Wh.grad[whOff + k] += dgVal * hPrev[k];
            dhPrevNew[k] += dgVal * this.Wh.data[whOff + k];
          }
        }
      }

      dhNext = dhPrevNew;
      dcNext = dcPrevNew;
    }

    return dInputs;
  }
}

/**
 * Model 2: Recurrent LSTM Sequence Classifier
 * Architecture:
 * - Stride-2 temporal frame grouping (16 sequence steps of 36 features)
 * - LSTM Layer (hidden=20, forget/input/cell/output gates)
 * - Temporal Mean Pooling over LSTM hidden states + Last Hidden State -> 40 dims
 * - Dropout (p=0.2)
 * - Dense (40 -> 8, Softmax)
 */
export class SequentialLSTMModel implements TrainableEmotionModel {
  public readonly modelName: ModelName = 'LSTM';
  private readonly H = 20;
  private readonly lstm: LSTMLayer;
  private readonly params: Record<string, ParamTensor>;

  constructor(seed = 202) {
    const rng = createRng(seed);
    this.lstm = new LSTMLayer(FRAME_FEATURE_DIM, this.H, rng);
    this.params = {
      Wx: this.lstm.Wx,
      Wh: this.lstm.Wh,
      blstm: this.lstm.b,
      Wout: makeParam(xavierInit(NUM_CLASSES * (this.H * 2), this.H * 2, NUM_CLASSES, rng), [
        NUM_CLASSES,
        this.H * 2,
      ]),
      bout: makeParam(new Float64Array(NUM_CLASSES), [NUM_CLASSES]),
    };
  }

  private downsampleSeq(seq: number[][]): number[][] {
    // Average adjacent frames (32 -> 16 steps) for crisp fast BPTT
    const out: number[][] = [];
    for (let t = 0; t < seq.length; t += 2) {
      const a = seq[t];
      const b = seq[Math.min(seq.length - 1, t + 1)];
      out.push(a.map((v, i) => 0.5 * (v + b[i])));
    }
    return out;
  }

  private forwardInternal(seq: number[][], training: boolean, rng?: () => number) {
    const subSeq = this.downsampleSeq(seq);
    const lstmCache = this.lstm.forward(subSeq);
    const T = subSeq.length;
    const feat = new Float64Array(this.H * 2);

    // Concat mean(h_t) and final h_T
    for (let j = 0; j < this.H; j++) {
      let sum = 0;
      for (let t = 0; t < T; t++) sum += lstmCache.hs[t][j];
      feat[j] = sum / T;
      feat[this.H + j] = lstmCache.hs[T - 1][j];
    }

    const dropMask = new Float64Array(this.H * 2);
    const dropRate = 0.2;
    const scale = 1 / (1 - dropRate);
    for (let i = 0; i < feat.length; i++) {
      if (training && rng) {
        const keep = rng() >= dropRate ? scale : 0;
        dropMask[i] = keep;
        feat[i] *= keep;
      } else {
        dropMask[i] = 1;
      }
    }

    const { Wout, bout } = this.params;
    const logits = new Float64Array(NUM_CLASSES);
    for (let k = 0; k < NUM_CLASSES; k++) {
      let sum = bout.data[k];
      const off = k * (this.H * 2);
      for (let i = 0; i < this.H * 2; i++) sum += Wout.data[off + i] * feat[i];
      logits[k] = sum;
    }

    return { subSeq, lstmCache, feat, dropMask, probs: softmax(logits) };
  }

  public predictProba(scaledSeq: number[][]): number[] {
    return this.forwardInternal(scaledSeq, false).probs;
  }

  public forwardAndBackward(
    scaledSeq: number[][],
    targetClass: number,
    classWeight: number,
    training: boolean,
    rng: () => number
  ): { loss: number; predicted: number } {
    const { subSeq, lstmCache, feat, dropMask, probs } = this.forwardInternal(scaledSeq, training, rng);
    const loss = -classWeight * Math.log(Math.max(1e-9, probs[targetClass]));
    let predicted = 0;
    for (let k = 1; k < NUM_CLASSES; k++) {
      if (probs[k] > probs[predicted]) predicted = k;
    }
    if (!training) return { loss, predicted };

    const { Wout, bout } = this.params;
    const dFeat = new Float64Array(this.H * 2);
    for (let k = 0; k < NUM_CLASSES; k++) {
      const dl = (probs[k] - (k === targetClass ? 1 : 0)) * classWeight;
      bout.grad[k] += dl;
      const off = k * (this.H * 2);
      for (let i = 0; i < this.H * 2; i++) {
        Wout.grad[off + i] += dl * feat[i];
        dFeat[i] += dl * Wout.data[off + i];
      }
    }
    for (let i = 0; i < dFeat.length; i++) dFeat[i] *= dropMask[i];

    const T = subSeq.length;
    const dHs: Float64Array[] = Array.from({ length: T }, () => new Float64Array(this.H));
    for (let j = 0; j < this.H; j++) {
      const meanG = dFeat[j] / T;
      for (let t = 0; t < T; t++) dHs[t][j] += meanG;
      dHs[T - 1][j] += dFeat[this.H + j];
    }

    this.lstm.backward(subSeq, lstmCache, dHs);
    return { loss, predicted };
  }

  public zeroGrad(): void {
    zeroGrads(this.params);
  }

  public step(stepNum: number, lr: number, batchSize: number): void {
    adamStep(this.params, stepNum, lr, 1e-4, batchSize);
  }

  public snapshotWeights(): Record<string, number[]> {
    const snap: Record<string, number[]> = {};
    for (const [k, p] of Object.entries(this.params)) {
      snap[k] = Array.from(p.data, (v) => Number(v.toFixed(6)));
    }
    return snap;
  }

  public loadWeights(weights: Record<string, number[]>): void {
    for (const [k, arr] of Object.entries(weights)) {
      if (this.params[k] && arr.length === this.params[k].data.length) {
        this.params[k].data.set(arr);
      }
    }
  }

  public getShapes(): Record<string, number[]> {
    const shapes: Record<string, number[]> = {};
    for (const [k, p] of Object.entries(this.params)) {
      shapes[k] = p.shape;
    }
    return shapes;
  }
}

/**
 * Model 3: Hybrid CNN-LSTM Architecture
 * - Conv1D (filters=14, kernel=3, ReLU) extracts local spectro-temporal patterns
 * - MaxPool1D (stride=2) downsamples to 15 temporal frames
 * - LSTM (hidden=18) models temporal emotion evolution across local acoustic motifs
 * - Dropout (p=0.2) -> Dense (36 -> 8, Softmax)
 */
export class HybridCNNLSTMModel implements TrainableEmotionModel {
  public readonly modelName: ModelName = 'CNN-LSTM';
  private readonly F = FRAME_FEATURE_DIM;
  private readonly C = 14;
  private readonly K = 3;
  private readonly H = 18;
  private readonly lstm: LSTMLayer;
  private readonly params: Record<string, ParamTensor>;

  constructor(seed = 303) {
    const rng = createRng(seed);
    this.lstm = new LSTMLayer(this.C, this.H, rng);
    this.params = {
      Wconv: makeParam(heInit(this.C * this.K * this.F, this.K * this.F, rng), [this.C, this.K, this.F]),
      bconv: makeParam(new Float64Array(this.C), [this.C]),
      Wx: this.lstm.Wx,
      Wh: this.lstm.Wh,
      blstm: this.lstm.b,
      Wout: makeParam(xavierInit(NUM_CLASSES * (this.H * 2), this.H * 2, NUM_CLASSES, rng), [
        NUM_CLASSES,
        this.H * 2,
      ]),
      bout: makeParam(new Float64Array(NUM_CLASSES), [NUM_CLASSES]),
    };
  }

  private forwardInternal(seq: number[][], training: boolean, rng?: () => number) {
    const T = seq.length;
    const convT = T - this.K + 1; // 30
    const { Wconv, bconv, Wout, bout } = this.params;

    const convOut = new Float64Array(convT * this.C);
    for (let t = 0; t < convT; t++) {
      for (let c = 0; c < this.C; c++) {
        let sum = bconv.data[c];
        const cOff = c * this.K * this.F;
        for (let k = 0; k < this.K; k++) {
          const frame = seq[t + k];
          const kOff = cOff + k * this.F;
          for (let f = 0; f < this.F; f++) {
            sum += Wconv.data[kOff + f] * frame[f];
          }
        }
        convOut[t * this.C + c] = sum > 0 ? sum : 0;
      }
    }

    // MaxPool1D stride=2 -> poolT = 15
    const poolT = Math.floor(convT / 2);
    const poolSeq: number[][] = [];
    const poolArg = new Int32Array(poolT * this.C);
    for (let pt = 0; pt < poolT; pt++) {
      const vec = new Array<number>(this.C);
      for (let c = 0; c < this.C; c++) {
        const t0 = pt * 2;
        const t1 = t0 + 1;
        const v0 = convOut[t0 * this.C + c];
        const v1 = convOut[t1 * this.C + c];
        if (v0 >= v1) {
          vec[c] = v0;
          poolArg[pt * this.C + c] = t0;
        } else {
          vec[c] = v1;
          poolArg[pt * this.C + c] = t1;
        }
      }
      poolSeq.push(vec);
    }

    // LSTM over pooled CNN feature maps
    const lstmCache = this.lstm.forward(poolSeq);
    const feat = new Float64Array(this.H * 2);
    for (let j = 0; j < this.H; j++) {
      let sum = 0;
      for (let t = 0; t < poolT; t++) sum += lstmCache.hs[t][j];
      feat[j] = sum / poolT;
      feat[this.H + j] = lstmCache.hs[poolT - 1][j];
    }

    const dropMask = new Float64Array(this.H * 2);
    const dropRate = 0.2;
    const scale = 1 / (1 - dropRate);
    for (let i = 0; i < feat.length; i++) {
      if (training && rng) {
        const keep = rng() >= dropRate ? scale : 0;
        dropMask[i] = keep;
        feat[i] *= keep;
      } else {
        dropMask[i] = 1;
      }
    }

    const logits = new Float64Array(NUM_CLASSES);
    for (let k = 0; k < NUM_CLASSES; k++) {
      let sum = bout.data[k];
      const off = k * (this.H * 2);
      for (let i = 0; i < this.H * 2; i++) sum += Wout.data[off + i] * feat[i];
      logits[k] = sum;
    }

    return { convT, convOut, poolT, poolSeq, poolArg, lstmCache, feat, dropMask, probs: softmax(logits) };
  }

  public predictProba(scaledSeq: number[][]): number[] {
    return this.forwardInternal(scaledSeq, false).probs;
  }

  public forwardAndBackward(
    scaledSeq: number[][],
    targetClass: number,
    classWeight: number,
    training: boolean,
    rng: () => number
  ): { loss: number; predicted: number } {
    const cache = this.forwardInternal(scaledSeq, training, rng);
    const { convOut, poolT, poolSeq, poolArg, lstmCache, feat, dropMask, probs } = cache;
    const loss = -classWeight * Math.log(Math.max(1e-9, probs[targetClass]));
    let predicted = 0;
    for (let k = 1; k < NUM_CLASSES; k++) {
      if (probs[k] > probs[predicted]) predicted = k;
    }
    if (!training) return { loss, predicted };

    const { Wconv, bconv, Wout, bout } = this.params;
    const dFeat = new Float64Array(this.H * 2);
    for (let k = 0; k < NUM_CLASSES; k++) {
      const dl = (probs[k] - (k === targetClass ? 1 : 0)) * classWeight;
      bout.grad[k] += dl;
      const off = k * (this.H * 2);
      for (let i = 0; i < this.H * 2; i++) {
        Wout.grad[off + i] += dl * feat[i];
        dFeat[i] += dl * Wout.data[off + i];
      }
    }
    for (let i = 0; i < dFeat.length; i++) dFeat[i] *= dropMask[i];

    const dHs: Float64Array[] = Array.from({ length: poolT }, () => new Float64Array(this.H));
    for (let j = 0; j < this.H; j++) {
      const meanG = dFeat[j] / poolT;
      for (let t = 0; t < poolT; t++) dHs[t][j] += meanG;
      dHs[poolT - 1][j] += dFeat[this.H + j];
    }

    const dPoolSeq = this.lstm.backward(poolSeq, lstmCache, dHs);

    // Backprop through MaxPool1D -> Conv1D
    for (let pt = 0; pt < poolT; pt++) {
      for (let c = 0; c < this.C; c++) {
        const dVal = dPoolSeq[pt][c];
        const origT = poolArg[pt * this.C + c];
        if (convOut[origT * this.C + c] <= 0) continue;

        bconv.grad[c] += dVal;
        const cOff = c * this.K * this.F;
        for (let k = 0; k < this.K; k++) {
          const frame = scaledSeq[origT + k];
          const kOff = cOff + k * this.F;
          for (let f = 0; f < this.F; f++) {
            Wconv.grad[kOff + f] += dVal * frame[f];
          }
        }
      }
    }

    return { loss, predicted };
  }

  public zeroGrad(): void {
    zeroGrads(this.params);
  }

  public step(stepNum: number, lr: number, batchSize: number): void {
    adamStep(this.params, stepNum, lr, 1e-4, batchSize);
  }

  public snapshotWeights(): Record<string, number[]> {
    const snap: Record<string, number[]> = {};
    for (const [k, p] of Object.entries(this.params)) {
      snap[k] = Array.from(p.data, (v) => Number(v.toFixed(6)));
    }
    return snap;
  }

  public loadWeights(weights: Record<string, number[]>): void {
    for (const [k, arr] of Object.entries(weights)) {
      if (this.params[k] && arr.length === this.params[k].data.length) {
        this.params[k].data.set(arr);
      }
    }
  }

  public getShapes(): Record<string, number[]> {
    const shapes: Record<string, number[]> = {};
    for (const [k, p] of Object.entries(this.params)) {
      shapes[k] = p.shape;
    }
    return shapes;
  }
}

export function createModelByName(name: ModelName): TrainableEmotionModel {
  if (name === 'CNN') return new TemporalCNNModel();
  if (name === 'LSTM') return new SequentialLSTMModel();
  return new HybridCNNLSTMModel();
}

export interface TrainingRunResult {
  model: TrainableEmotionModel;
  artifact: SerializedModelArtifact;
  history: TrainingEpochRecord[];
}

/**
 * Trains a neural network with mini-batch Adam, cosine LR decay, class weights,
 * and early stopping based on validation loss (restoring best validation checkpoint).
 */
export function trainNeuralModel(
  modelName: ModelName,
  trainX: number[][][],
  trainY: number[],
  valX: number[][][],
  valY: number[],
  classWeights: number[],
  scaler: FeatureScaler,
  options: { epochs?: number; initialLr?: number; batchSize?: number; patience?: number } = {}
): TrainingRunResult {
  const epochs = options.epochs ?? 24;
  const initialLr = options.initialLr ?? (modelName === 'CNN' ? 0.008 : 0.006);
  const batchSize = options.batchSize ?? 8;
  const patience = options.patience ?? 7;

  const model = createModelByName(modelName);
  const rng = createRng(modelName === 'CNN' ? 11 : modelName === 'LSTM' ? 22 : 33);
  const history: TrainingEpochRecord[] = [];

  let bestValLoss = Infinity;
  let bestValAcc = 0;
  let bestWeights = model.snapshotWeights();
  let epochsWithoutImprove = 0;
  let globalStep = 0;

  const indices = Array.from({ length: trainX.length }, (_, i) => i);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    // Deterministic Fisher-Yates shuffle each epoch
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }

    // Cosine annealing LR schedule
    const lr = initialLr * (0.15 + 0.85 * 0.5 * (1 + Math.cos((Math.PI * (epoch - 1)) / epochs)));

    let trainLossSum = 0;
    let trainCorrect = 0;

    for (let start = 0; start < indices.length; start += batchSize) {
      const end = Math.min(indices.length, start + batchSize);
      const curBatch = end - start;
      model.zeroGrad();

      for (let b = start; b < end; b++) {
        const idx = indices[b];
        const y = trainY[idx];
        const w = classWeights[y] ?? 1.0;
        const { loss, predicted } = model.forwardAndBackward(trainX[idx], y, w, true, rng);
        trainLossSum += loss;
        if (predicted === y) trainCorrect++;
      }

      globalStep++;
      model.step(globalStep, lr, curBatch);
    }

    const trainAcc = trainCorrect / Math.max(1, trainX.length);
    const trainLoss = trainLossSum / Math.max(1, trainX.length);

    // Validation evaluation
    let valLossSum = 0;
    let valCorrect = 0;
    for (let i = 0; i < valX.length; i++) {
      const y = valY[i];
      const w = classWeights[y] ?? 1.0;
      const { loss, predicted } = model.forwardAndBackward(valX[i], y, w, false, rng);
      valLossSum += loss;
      if (predicted === y) valCorrect++;
    }

    const valAcc = valCorrect / Math.max(1, valX.length);
    const valLoss = valLossSum / Math.max(1, valX.length);

    history.push({
      model_name: modelName,
      epoch,
      training_accuracy: Number(trainAcc.toFixed(4)),
      validation_accuracy: Number(valAcc.toFixed(4)),
      training_loss: Number(trainLoss.toFixed(4)),
      validation_loss: Number(valLoss.toFixed(4)),
    });

    // Checkpoint best validation model
    if (valLoss < bestValLoss - 1e-4 || (Math.abs(valLoss - bestValLoss) <= 1e-4 && valAcc > bestValAcc)) {
      bestValLoss = valLoss;
      bestValAcc = valAcc;
      bestWeights = model.snapshotWeights();
      epochsWithoutImprove = 0;
    } else {
      epochsWithoutImprove++;
      if (epochsWithoutImprove >= patience && epoch >= 12) {
        break;
      }
    }
  }

  // Restore best checkpoint
  model.loadWeights(bestWeights);

  const artifact: SerializedModelArtifact = {
    model_name: modelName,
    version: '1.0.0',
    input_shape: [SEQUENCE_STEPS, FRAME_FEATURE_DIM],
    num_classes: NUM_CLASSES,
    classes: EMOTIONS,
    scaler,
    trained_at: new Date().toISOString(),
    best_val_loss: Number(bestValLoss.toFixed(4)),
    best_val_accuracy: Number(bestValAcc.toFixed(4)),
    weights: bestWeights,
    shapes: model.getShapes(),
  };

  return { model, artifact, history };
}

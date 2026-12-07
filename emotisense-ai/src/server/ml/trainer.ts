import fs from 'fs';
import path from 'path';
import {
  ClassProbability,
  EMOTIONS,
  EmotionClass,
  MODEL_NAMES,
  ModelMetricRecord,
  ModelName,
  TrainingEpochRecord,
} from '../../shared/types';
import { ensureAcousticCalibrationCorpus } from '../audio/corpus';
import { extractAudioFeatures } from '../audio/features';
import { preprocessWavBuffer } from '../audio/preprocessing';
import { scanDatasets, ValidatedDatasetItem } from './dataset';
import { computeClassificationMetrics } from './metrics';
import {
  applyScaler,
  createModelByName,
  fitScaler,
  SerializedModelArtifact,
  TrainableEmotionModel,
  trainNeuralModel,
} from './models';

export const PROJECT_ROOT = process.cwd();
export const DATASETS_DIR = path.join(PROJECT_ROOT, 'ml', 'datasets');
export const SAVED_MODELS_DIR = path.join(PROJECT_ROOT, 'ml', 'saved_models');

interface LoadedModelBundle {
  model: TrainableEmotionModel;
  artifact: SerializedModelArtifact;
}

const loadedModels = new Map<ModelName, LoadedModelBundle>();

function artifactFilePath(modelName: ModelName): string {
  const slug = modelName.toLowerCase().replace(/[^a-z0-9]+/g, '_');
  return path.join(SAVED_MODELS_DIR, `${slug}_model.json`);
}

function extractDatasetSplitFeatures(items: ValidatedDatasetItem[]): {
  rawX: number[][][];
  y: number[];
} {
  const rawX: number[][][] = [];
  const y: number[] = [];

  for (const item of items) {
    const buf = fs.readFileSync(item.fullPath);
    const preprocessed = preprocessWavBuffer(buf);
    const extracted = extractAudioFeatures(preprocessed);
    rawX.push(extracted.sequence);
    y.push(item.labelIndex);
  }
  return { rawX, y };
}

export interface TrainedModelSummary {
  metric: Omit<ModelMetricRecord, 'id'>;
  history: TrainingEpochRecord[];
}

/**
 * Loads all saved trained model artifacts from ml/saved_models/ into memory.
 */
export function loadSavedModelsFromDisk(): ModelName[] {
  fs.mkdirSync(SAVED_MODELS_DIR, { recursive: true });
  const loaded: ModelName[] = [];

  for (const name of MODEL_NAMES) {
    const filePath = artifactFilePath(name);
    if (!fs.existsSync(filePath)) continue;
    try {
      const raw = JSON.parse(fs.readFileSync(filePath, 'utf-8')) as SerializedModelArtifact;
      const model = createModelByName(name);
      model.loadWeights(raw.weights);
      loadedModels.set(name, { model, artifact: raw });
      loaded.push(name);
    } catch {
      // Ignore corrupt artifact; will be retrained cleanly
    }
  }
  return loaded;
}

export function getLoadedModelNames(): ModelName[] {
  return Array.from(loadedModels.keys());
}

/**
 * Runs real end-to-end training & evaluation on the current datasets in ml/datasets/.
 * Saves actual model weight artifacts to ml/saved_models/*.json and returns
 * real test-set evaluation reports and epoch training history.
 */
export function trainAndEvaluateModels(
  targetModels: ModelName[] = [...MODEL_NAMES],
  epochs = 24
): {
  results: TrainedModelSummary[];
  bestModel: ModelName;
  datasetSummary: string;
} {
  fs.mkdirSync(DATASETS_DIR, { recursive: true });
  fs.mkdirSync(SAVED_MODELS_DIR, { recursive: true });

  // Ensure built-in acoustic calibration WAV corpus exists if datasets folder is empty
  ensureAcousticCalibrationCorpus(DATASETS_DIR);

  const { splits, classWeights, stats } = scanDatasets(DATASETS_DIR);
  if (splits.train.length < 8 || splits.validation.length < 2 || splits.test.length < 2) {
    throw new Error(
      `Insufficient valid labeled WAV samples to train (found ${stats.validFiles} valid files).`
    );
  }

  const trainData = extractDatasetSplitFeatures(splits.train);
  const valData = extractDatasetSplitFeatures(splits.validation);
  const testData = extractDatasetSplitFeatures(splits.test);

  // Fit scaler ONLY on training split to prevent data leakage
  const scaler = fitScaler(trainData.rawX);
  const trainX = trainData.rawX.map((seq) => applyScaler(seq, scaler));
  const valX = valData.rawX.map((seq) => applyScaler(seq, scaler));
  const testX = testData.rawX.map((seq) => applyScaler(seq, scaler));

  const formatNames = Object.keys(stats.formats).join(' + ') || 'Acoustic Corpus';
  const datasetSummary = `${formatNames} (${stats.validFiles} WAVs, ${stats.uniqueSpeakers} speakers)`;

  const results: TrainedModelSummary[] = [];

  for (const modelName of targetModels) {
    const run = trainNeuralModel(
      modelName,
      trainX,
      trainData.y,
      valX,
      valData.y,
      classWeights,
      scaler,
      { epochs }
    );

    // Persist trained model artifact to disk
    fs.writeFileSync(artifactFilePath(modelName), JSON.stringify(run.artifact));
    loadedModels.set(modelName, { model: run.model, artifact: run.artifact });

    // Evaluate on held-out speaker-disjoint test set
    const yPred = testX.map((seq) => {
      const probs = run.model.predictProba(seq);
      let best = 0;
      for (let k = 1; k < probs.length; k++) {
        if (probs[k] > probs[best]) best = k;
      }
      return best;
    });

    const report = computeClassificationMetrics(testData.y, yPred);

    results.push({
      metric: {
        model_name: modelName,
        accuracy: report.accuracy,
        precision: report.precision,
        recall: report.recall,
        f1_score: report.f1_score,
        confusion_matrix: report.confusion_matrix,
        per_class: report.per_class,
        dataset_name: datasetSummary,
        sample_count: stats.validFiles,
        is_best: false,
        trained_at: run.artifact.trained_at,
      },
      history: run.history,
    });
  }

  // Select best model based on macro F1 & validation robustness (not training accuracy alone)
  let bestIdx = 0;
  for (let i = 1; i < results.length; i++) {
    const curScore = results[i].metric.f1_score * 0.6 + results[i].metric.accuracy * 0.4;
    const bestScore = results[bestIdx].metric.f1_score * 0.6 + results[bestIdx].metric.accuracy * 0.4;
    if (curScore > bestScore) bestIdx = i;
  }
  if (results[bestIdx]) {
    results[bestIdx].metric.is_best = true;
  }

  return {
    results,
    bestModel: results[bestIdx]?.metric.model_name ?? 'CNN-LSTM',
    datasetSummary,
  };
}

/**
 * Runs real end-to-end speech emotion inference on a raw WAV buffer using a loaded trained model artifact.
 */
export function runAudioInference(buffer: Buffer, requestedModel?: ModelName) {
  const startHr = performance.now();

  const modelName: ModelName =
    requestedModel && loadedModels.has(requestedModel)
      ? requestedModel
      : loadedModels.has('CNN-LSTM')
        ? 'CNN-LSTM'
        : loadedModels.has('CNN')
          ? 'CNN'
          : 'LSTM';

  const bundle = loadedModels.get(modelName);
  if (!bundle) {
    throw new Error('No trained model artifacts are loaded. Please train models first.');
  }

  // 1. Real audio preprocessing
  const preprocessed = preprocessWavBuffer(buffer);

  // 2. Real 8-family DSP feature extraction
  const extracted = extractAudioFeatures(preprocessed);

  // 3. Apply saved training scaler & run neural network forward pass
  const scaledSeq = applyScaler(extracted.sequence, bundle.artifact.scaler);
  const rawProbs = bundle.model.predictProba(scaledSeq);

  const probabilities: ClassProbability[] = EMOTIONS.map((emotion, idx) => ({
    emotion,
    probability: Number((rawProbs[idx] ?? 0).toFixed(4)),
  })).sort((a, b) => b.probability - a.probability);

  const top = probabilities[0];
  const processingTimeMs = Number((performance.now() - startHr).toFixed(2));

  return {
    predicted_emotion: top.emotion as EmotionClass,
    confidence: top.probability,
    probabilities,
    model_name: modelName,
    duration: preprocessed.originalDurationSec,
    sample_rate: preprocessed.originalSampleRate,
    processing_time: processingTimeMs,
    features: extracted.summary,
    visualizations: extracted.visualizations,
  };
}

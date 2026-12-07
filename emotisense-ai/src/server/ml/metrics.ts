import { EMOTIONS, PerClassMetric } from '../../shared/types';

export interface EvaluationReport {
  accuracy: number;
  precision: number; // Weighted macro precision
  recall: number; // Weighted macro recall
  f1_score: number; // Weighted macro F1
  confusion_matrix: number[][];
  per_class: PerClassMetric[];
}

/**
 * Computes exact Accuracy, Precision, Recall, F1-Score, 8x8 Confusion Matrix,
 * and Per-Emotion classification report from true vs predicted class indices.
 */
export function computeClassificationMetrics(
  yTrue: number[],
  yPred: number[]
): EvaluationReport {
  const numClasses = EMOTIONS.length;
  const cm: number[][] = Array.from({ length: numClasses }, () =>
    Array.from({ length: numClasses }, () => 0)
  );

  const n = Math.min(yTrue.length, yPred.length);
  let correct = 0;

  for (let i = 0; i < n; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    if (t >= 0 && t < numClasses && p >= 0 && p < numClasses) {
      cm[t][p]++;
      if (t === p) correct++;
    }
  }

  const perClass: PerClassMetric[] = [];
  let weightedPrecision = 0;
  let weightedRecall = 0;
  let weightedF1 = 0;
  let totalSupport = 0;

  for (let c = 0; c < numClasses; c++) {
    const tp = cm[c][c];
    let support = 0;
    let predictedPos = 0;
    for (let j = 0; j < numClasses; j++) {
      support += cm[c][j];
      predictedPos += cm[j][c];
    }

    const precision = predictedPos > 0 ? tp / predictedPos : 0;
    const recall = support > 0 ? tp / support : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    perClass.push({
      emotion: EMOTIONS[c],
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1_score: Number(f1.toFixed(4)),
      support,
    });

    weightedPrecision += precision * support;
    weightedRecall += recall * support;
    weightedF1 += f1 * support;
    totalSupport += support;
  }

  const accuracy = n > 0 ? correct / n : 0;
  const denom = Math.max(1, totalSupport);

  return {
    accuracy: Number(accuracy.toFixed(4)),
    precision: Number((weightedPrecision / denom).toFixed(4)),
    recall: Number((weightedRecall / denom).toFixed(4)),
    f1_score: Number((weightedF1 / denom).toFixed(4)),
    confusion_matrix: cm,
    per_class: perClass,
  };
}

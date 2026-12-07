import path from 'path';
import { DatabaseSync } from 'node:sqlite';
import {
  ClassProbability,
  DashboardStats,
  EMOTIONS,
  EmotionClass,
  FeatureSummary,
  MODEL_NAMES,
  ModelMetricRecord,
  ModelName,
  PerClassMetric,
  PredictionRecord,
  TrainingEpochRecord,
} from '../../shared/types';

const DB_PATH = path.join(process.cwd(), 'emotisense.db');

let dbInstance: DatabaseSync | null = null;

export function getDb(): DatabaseSync {
  if (dbInstance) return dbInstance;

  const db = new DatabaseSync(DB_PATH);
  db.exec('PRAGMA journal_mode = WAL;');
  db.exec('PRAGMA foreign_keys = ON;');

  // Exact schema matching project specification:
  // AudioRecords, Predictions, ModelMetrics, TrainingHistory
  db.exec(`
    CREATE TABLE IF NOT EXISTS AudioRecords (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      filename TEXT NOT NULL,
      duration REAL NOT NULL,
      sample_rate INTEGER NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS Predictions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      audio_id INTEGER REFERENCES AudioRecords(id) ON DELETE SET NULL,
      filename TEXT NOT NULL,
      predicted_emotion TEXT NOT NULL,
      confidence REAL NOT NULL,
      probabilities_json TEXT NOT NULL,
      model_name TEXT NOT NULL,
      duration REAL NOT NULL,
      sample_rate INTEGER NOT NULL,
      processing_time REAL NOT NULL,
      source_type TEXT NOT NULL DEFAULT 'upload',
      features_json TEXT,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS ModelMetrics (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      model_name TEXT NOT NULL UNIQUE,
      accuracy REAL NOT NULL,
      precision REAL NOT NULL,
      recall REAL NOT NULL,
      f1_score REAL NOT NULL,
      confusion_matrix_json TEXT NOT NULL,
      per_class_json TEXT NOT NULL,
      dataset_name TEXT NOT NULL,
      sample_count INTEGER NOT NULL,
      is_best INTEGER NOT NULL DEFAULT 0,
      trained_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS TrainingHistory (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      model_name TEXT NOT NULL,
      epoch INTEGER NOT NULL,
      training_accuracy REAL NOT NULL,
      validation_accuracy REAL NOT NULL,
      training_loss REAL NOT NULL,
      validation_loss REAL NOT NULL
    );

    CREATE INDEX IF NOT EXISTS idx_predictions_created ON Predictions(created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_history_model_epoch ON TrainingHistory(model_name, epoch);
  `);

  dbInstance = db;
  return db;
}

export function insertAudioRecord(
  filename: string,
  duration: number,
  sampleRate: number
): number {
  const db = getDb();
  const stmt = db.prepare(
    'INSERT INTO AudioRecords (filename, duration, sample_rate, created_at) VALUES (?, ?, ?, ?)'
  );
  const res = stmt.run(filename, duration, sampleRate, new Date().toISOString());
  return Number(res.lastInsertRowid);
}

export interface InsertPredictionInput {
  audio_id: number | null;
  filename: string;
  predicted_emotion: EmotionClass;
  confidence: number;
  probabilities: ClassProbability[];
  model_name: ModelName;
  duration: number;
  sample_rate: number;
  processing_time: number;
  source_type: 'upload' | 'live' | 'sample';
  features?: FeatureSummary;
}

export function insertPrediction(input: InsertPredictionInput): { id: number; created_at: string } {
  const db = getDb();
  const created_at = new Date().toISOString();
  const stmt = db.prepare(`
    INSERT INTO Predictions (
      audio_id, filename, predicted_emotion, confidence, probabilities_json,
      model_name, duration, sample_rate, processing_time, source_type,
      features_json, created_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `);
  const res = stmt.run(
    input.audio_id,
    input.filename,
    input.predicted_emotion,
    input.confidence,
    JSON.stringify(input.probabilities),
    input.model_name,
    input.duration,
    input.sample_rate,
    input.processing_time,
    input.source_type,
    input.features ? JSON.stringify(input.features) : null,
    created_at
  );
  return { id: Number(res.lastInsertRowid), created_at };
}

function mapPredictionRow(row: Record<string, unknown>): PredictionRecord {
  return {
    id: Number(row.id),
    audio_id: row.audio_id === null || row.audio_id === undefined ? null : Number(row.audio_id),
    filename: String(row.filename),
    predicted_emotion: String(row.predicted_emotion) as EmotionClass,
    confidence: Number(row.confidence),
    probabilities: JSON.parse(String(row.probabilities_json)) as ClassProbability[],
    model_name: String(row.model_name) as ModelName,
    duration: Number(row.duration),
    sample_rate: Number(row.sample_rate),
    processing_time: Number(row.processing_time),
    source_type: String(row.source_type) as 'upload' | 'live' | 'sample',
    created_at: String(row.created_at),
    features: row.features_json ? (JSON.parse(String(row.features_json)) as FeatureSummary) : undefined,
  };
}

export function listPredictions(limit = 100, emotion?: string, modelName?: string): PredictionRecord[] {
  const db = getDb();
  const clauses: string[] = [];
  const params: (string | number)[] = [];

  if (emotion && EMOTIONS.includes(emotion as EmotionClass)) {
    clauses.push('predicted_emotion = ?');
    params.push(emotion);
  }
  if (modelName && MODEL_NAMES.includes(modelName as ModelName)) {
    clauses.push('model_name = ?');
    params.push(modelName);
  }

  const where = clauses.length ? `WHERE ${clauses.join(' AND ')}` : '';
  const safeLimit = Math.max(1, Math.min(500, Math.floor(limit)));
  const rows = db
    .prepare(`SELECT * FROM Predictions ${where} ORDER BY id DESC LIMIT ?`)
    .all(...params, safeLimit) as Record<string, unknown>[];

  return rows.map(mapPredictionRow);
}

export function getPredictionById(id: number): PredictionRecord | null {
  const db = getDb();
  const row = db.prepare('SELECT * FROM Predictions WHERE id = ?').get(id) as
    | Record<string, unknown>
    | undefined;
  return row ? mapPredictionRow(row) : null;
}

export function deletePredictionById(id: number): boolean {
  const db = getDb();
  const existing = db.prepare('SELECT audio_id FROM Predictions WHERE id = ?').get(id) as
    | { audio_id: number | null }
    | undefined;
  if (!existing) return false;

  const res = db.prepare('DELETE FROM Predictions WHERE id = ?').run(id);
  if (existing.audio_id !== null) {
    db.prepare('DELETE FROM AudioRecords WHERE id = ?').run(existing.audio_id);
  }
  return Number(res.changes) > 0;
}

export function clearAllPredictions(): number {
  const db = getDb();
  const res = db.prepare('DELETE FROM Predictions').run();
  db.prepare('DELETE FROM AudioRecords').run();
  return Number(res.changes);
}

export function saveModelMetricsAndHistory(
  metrics: Omit<ModelMetricRecord, 'id'>[],
  histories: TrainingEpochRecord[]
): void {
  const db = getDb();

  // Clear previous is_best flags if updating multiple models
  if (metrics.some((m) => m.is_best)) {
    db.prepare('UPDATE ModelMetrics SET is_best = 0').run();
  }

  const upsertMetric = db.prepare(`
    INSERT INTO ModelMetrics (
      model_name, accuracy, precision, recall, f1_score,
      confusion_matrix_json, per_class_json, dataset_name,
      sample_count, is_best, trained_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(model_name) DO UPDATE SET
      accuracy = excluded.accuracy,
      precision = excluded.precision,
      recall = excluded.recall,
      f1_score = excluded.f1_score,
      confusion_matrix_json = excluded.confusion_matrix_json,
      per_class_json = excluded.per_class_json,
      dataset_name = excluded.dataset_name,
      sample_count = excluded.sample_count,
      is_best = excluded.is_best,
      trained_at = excluded.trained_at
  `);

  for (const m of metrics) {
    upsertMetric.run(
      m.model_name,
      m.accuracy,
      m.precision,
      m.recall,
      m.f1_score,
      JSON.stringify(m.confusion_matrix),
      JSON.stringify(m.per_class),
      m.dataset_name,
      m.sample_count,
      m.is_best ? 1 : 0,
      m.trained_at
    );
  }

  // Replace epoch history for the trained models
  const trainedModelNames = Array.from(new Set(histories.map((h) => h.model_name)));
  const delHist = db.prepare('DELETE FROM TrainingHistory WHERE model_name = ?');
  for (const name of trainedModelNames) {
    delHist.run(name);
  }

  const insHist = db.prepare(`
    INSERT INTO TrainingHistory (
      model_name, epoch, training_accuracy, validation_accuracy, training_loss, validation_loss
    ) VALUES (?, ?, ?, ?, ?, ?)
  `);
  for (const h of histories) {
    insHist.run(
      h.model_name,
      h.epoch,
      h.training_accuracy,
      h.validation_accuracy,
      h.training_loss,
      h.validation_loss
    );
  }

  // Recompute best model across all stored models in DB by weighted F1 + Accuracy
  const allMetrics = getAllModelMetrics();
  if (allMetrics.length > 0) {
    let best = allMetrics[0];
    for (const m of allMetrics) {
      if (m.f1_score * 0.6 + m.accuracy * 0.4 > best.f1_score * 0.6 + best.accuracy * 0.4) {
        best = m;
      }
    }
    db.prepare('UPDATE ModelMetrics SET is_best = 0').run();
    db.prepare('UPDATE ModelMetrics SET is_best = 1 WHERE model_name = ?').run(best.model_name);
  }
}

export function getAllModelMetrics(): ModelMetricRecord[] {
  const db = getDb();
  const rows = db
    .prepare('SELECT * FROM ModelMetrics ORDER BY is_best DESC, f1_score DESC')
    .all() as Record<string, unknown>[];

  return rows.map((row) => ({
    id: Number(row.id),
    model_name: String(row.model_name) as ModelName,
    accuracy: Number(row.accuracy),
    precision: Number(row.precision),
    recall: Number(row.recall),
    f1_score: Number(row.f1_score),
    confusion_matrix: JSON.parse(String(row.confusion_matrix_json)) as number[][],
    per_class: JSON.parse(String(row.per_class_json)) as PerClassMetric[],
    dataset_name: String(row.dataset_name),
    sample_count: Number(row.sample_count),
    is_best: Number(row.is_best) === 1,
    trained_at: String(row.trained_at),
  }));
}

export function getTrainingHistory(modelName?: ModelName): TrainingEpochRecord[] {
  const db = getDb();
  const rows = modelName
    ? (db
        .prepare('SELECT * FROM TrainingHistory WHERE model_name = ? ORDER BY epoch ASC')
        .all(modelName) as Record<string, unknown>[])
    : (db
        .prepare('SELECT * FROM TrainingHistory ORDER BY model_name ASC, epoch ASC')
        .all() as Record<string, unknown>[]);

  return rows.map((row) => ({
    id: Number(row.id),
    model_name: String(row.model_name) as ModelName,
    epoch: Number(row.epoch),
    training_accuracy: Number(row.training_accuracy),
    validation_accuracy: Number(row.validation_accuracy),
    training_loss: Number(row.training_loss),
    validation_loss: Number(row.validation_loss),
  }));
}

export function getDashboardStats(): DashboardStats {
  const db = getDb();

  const totalPredRow = db.prepare('SELECT COUNT(*) as cnt FROM Predictions').get() as { cnt: number };
  const totalAudioRow = db.prepare('SELECT COUNT(*) as cnt FROM AudioRecords').get() as { cnt: number };
  const avgRow = db
    .prepare(
      'SELECT COALESCE(AVG(confidence), 0) as avg_conf, COALESCE(AVG(processing_time), 0) as avg_time FROM Predictions'
    )
    .get() as { avg_conf: number; avg_time: number };

  const emoRows = db
    .prepare(
      'SELECT predicted_emotion as emotion, COUNT(*) as cnt FROM Predictions GROUP BY predicted_emotion'
    )
    .all() as { emotion: string; cnt: number }[];
  const emoMap = new Map(emoRows.map((r) => [r.emotion, Number(r.cnt)]));

  const modelRows = db
    .prepare(
      'SELECT model_name, COUNT(*) as cnt, AVG(confidence) as avg_conf FROM Predictions GROUP BY model_name'
    )
    .all() as { model_name: string; cnt: number; avg_conf: number }[];

  const trendRows = db
    .prepare(`
      SELECT substr(created_at, 1, 10) as day, COUNT(*) as cnt, AVG(confidence) as avg_conf
      FROM Predictions
      GROUP BY day
      ORDER BY day ASC
      LIMIT 30
    `)
    .all() as { day: string; cnt: number; avg_conf: number }[];

  const metrics = getAllModelMetrics();
  const bestMetric = metrics.find((m) => m.is_best) ?? metrics[0];

  return {
    totalPredictions: Number(totalPredRow.cnt),
    totalAudioRecords: Number(totalAudioRow.cnt),
    bestModel: bestMetric?.model_name ?? 'CNN-LSTM',
    bestModelAccuracy: bestMetric?.accuracy ?? 0,
    avgConfidence: Number(Number(avgRow.avg_conf).toFixed(4)),
    avgProcessingTimeMs: Number(Number(avgRow.avg_time).toFixed(1)),
    emotionDistribution: EMOTIONS.map((emotion) => ({
      emotion,
      count: emoMap.get(emotion) ?? 0,
    })),
    modelUsage: MODEL_NAMES.map((name) => {
      const found = modelRows.find((r) => r.model_name === name);
      return {
        model_name: name,
        count: found ? Number(found.cnt) : 0,
        avg_confidence: found ? Number(Number(found.avg_conf).toFixed(4)) : 0,
      };
    }),
    recentPredictions: listPredictions(8),
    dailyTrend: trendRows.map((r) => ({
      date: r.day,
      count: Number(r.cnt),
      avgConfidence: Number(Number(r.avg_conf).toFixed(4)),
    })),
  };
}

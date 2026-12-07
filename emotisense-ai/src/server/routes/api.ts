import express, { Request, Response } from 'express';
import fs from 'fs';
import multer from 'multer';
import path from 'path';
import { MODEL_NAMES, ModelName, PredictionResult } from '../../shared/types';
import { AudioValidationError } from '../audio/wav';
import {
  clearAllPredictions,
  deletePredictionById,
  getAllModelMetrics,
  getDashboardStats,
  getPredictionById,
  getTrainingHistory,
  insertAudioRecord,
  insertPrediction,
  listPredictions,
  saveModelMetricsAndHistory,
} from '../db/database';
import { scanDatasets } from '../ml/dataset';
import {
  DATASETS_DIR,
  getLoadedModelNames,
  runAudioInference,
  trainAndEvaluateModels,
} from '../ml/trainer';

const DISCLAIMER =
  'EMOTISENSE AI analyzes acoustic vocal patterns associated with emotional expression. Scores reflect uncalibrated model softmax probabilities and do not measure or prove a speaker’s internal emotional state.';

const MAX_AUDIO_BYTES = 15 * 1024 * 1024; // 15 MB

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_AUDIO_BYTES,
    files: 50,
  },
});

function sanitizeFilename(raw: string): string {
  const base = path.basename(raw || 'audio.wav');
  const cleaned = base.replace(/[^a-zA-Z0-9._-]/g, '_');
  return cleaned.length > 0 ? cleaned.slice(0, 120) : 'audio.wav';
}

function parseModelName(raw: unknown): ModelName | undefined {
  if (typeof raw !== 'string') return undefined;
  const normalized = raw.trim().toUpperCase();
  if (normalized === 'CNN') return 'CNN';
  if (normalized === 'LSTM') return 'LSTM';
  if (normalized === 'CNN-LSTM' || normalized === 'CNN_LSTM') return 'CNN-LSTM';
  return undefined;
}

/**
 * Safely resolves a dataset-relative path inside DATASETS_DIR using trailing path.sep confinement.
 */
function resolveSafeDatasetPath(relativePath: string): string | null {
  if (!relativePath || typeof relativePath !== 'string') return null;
  const baseResolved = path.resolve(DATASETS_DIR);
  const targetResolved = path.resolve(baseResolved, relativePath);
  if (!targetResolved.startsWith(baseResolved + path.sep)) {
    return null;
  }
  return targetResolved;
}

export function createApiRouter(): express.Router {
  const router = express.Router();

  // Security headers for API responses
  router.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    next();
  });

  // 1. GET /api/health
  router.get('/health', (_req: Request, res: Response) => {
    const loadedModels = getLoadedModelNames();
    res.json({
      status: 'ok',
      service: 'EMOTISENSE AI Backend',
      loaded_models: loadedModels,
      database: 'sqlite',
      timestamp: new Date().toISOString(),
    });
  });

  // 2. POST /api/predict (uploaded WAV audio OR dataset sample path)
  router.post('/predict', upload.single('audio'), (req: Request, res: Response) => {
    try {
      const requestedModel = parseModelName(req.body?.model_name);
      const samplePath = typeof req.body?.sample_path === 'string' ? req.body.sample_path : null;

      let buffer: Buffer;
      let filename: string;
      let sourceType: 'upload' | 'sample' = 'upload';

      if (req.file) {
        buffer = req.file.buffer;
        filename = sanitizeFilename(req.file.originalname);
      } else if (samplePath) {
        const resolved = resolveSafeDatasetPath(samplePath);
        if (!resolved || !fs.existsSync(resolved) || !resolved.toLowerCase().endsWith('.wav')) {
          res.status(400).json({ error: 'Requested dataset WAV sample was not found or is invalid.' });
          return;
        }
        buffer = fs.readFileSync(resolved);
        filename = sanitizeFilename(path.basename(resolved));
        sourceType = 'sample';
      } else {
        res.status(400).json({ error: 'No audio file uploaded. Please attach a WAV audio recording.' });
        return;
      }

      const inference = runAudioInference(buffer, requestedModel);
      const audioId = insertAudioRecord(filename, inference.duration, inference.sample_rate);
      const inserted = insertPrediction({
        audio_id: audioId,
        filename,
        predicted_emotion: inference.predicted_emotion,
        confidence: inference.confidence,
        probabilities: inference.probabilities,
        model_name: inference.model_name,
        duration: inference.duration,
        sample_rate: inference.sample_rate,
        processing_time: inference.processing_time,
        source_type: sourceType,
        features: inference.features,
      });

      const response: PredictionResult = {
        id: inserted.id,
        audio_id: audioId,
        filename,
        predicted_emotion: inference.predicted_emotion,
        confidence: inference.confidence,
        probabilities: inference.probabilities,
        model_name: inference.model_name,
        duration: inference.duration,
        sample_rate: inference.sample_rate,
        processing_time: inference.processing_time,
        source_type: sourceType,
        stored_audio: true,
        created_at: inserted.created_at,
        features: inference.features,
        visualizations: inference.visualizations,
        disclaimer: DISCLAIMER,
      };

      res.status(200).json(response);
    } catch (err) {
      if (err instanceof AudioValidationError) {
        res.status(err.statusCode).json({ error: err.message });
        return;
      }
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Unexpected inference error.',
      });
    }
  });

  // 3. POST /api/predict/live (microphone WAV recording — does NOT persist raw audio by default)
  router.post('/predict/live', upload.single('audio'), (req: Request, res: Response) => {
    try {
      if (!req.file) {
        res.status(400).json({ error: 'No microphone audio payload received.' });
        return;
      }

      const requestedModel = parseModelName(req.body?.model_name);
      const persistAudio = req.body?.save_audio === 'true';
      const filename = `mic_capture_${new Date().toISOString().replace(/[:.]/g, '-')}.wav`;

      const inference = runAudioInference(req.file.buffer, requestedModel);

      // Privacy default: do NOT store microphone recording in AudioRecords unless explicitly requested
      const audioId = persistAudio
        ? insertAudioRecord(filename, inference.duration, inference.sample_rate)
        : null;

      const inserted = insertPrediction({
        audio_id: audioId,
        filename,
        predicted_emotion: inference.predicted_emotion,
        confidence: inference.confidence,
        probabilities: inference.probabilities,
        model_name: inference.model_name,
        duration: inference.duration,
        sample_rate: inference.sample_rate,
        processing_time: inference.processing_time,
        source_type: 'live',
        features: inference.features,
      });

      const response: PredictionResult = {
        id: inserted.id,
        audio_id: audioId,
        filename,
        predicted_emotion: inference.predicted_emotion,
        confidence: inference.confidence,
        probabilities: inference.probabilities,
        model_name: inference.model_name,
        duration: inference.duration,
        sample_rate: inference.sample_rate,
        processing_time: inference.processing_time,
        source_type: 'live',
        stored_audio: persistAudio,
        created_at: inserted.created_at,
        features: inference.features,
        visualizations: inference.visualizations,
        disclaimer: DISCLAIMER,
      };

      res.status(200).json(response);
    } catch (err) {
      if (err instanceof AudioValidationError) {
        res.status(err.statusCode).json({ error: err.message });
        return;
      }
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Live microphone analysis failed.',
      });
    }
  });

  // 4. POST /api/upload-audio (validates WAV file and registers an AudioRecord)
  router.post('/upload-audio', upload.single('audio'), (req: Request, res: Response) => {
    try {
      if (!req.file) {
        res.status(400).json({ error: 'No audio file uploaded.' });
        return;
      }
      const filename = sanitizeFilename(req.file.originalname);
      const inference = runAudioInference(req.file.buffer, parseModelName(req.body?.model_name));
      const audioId = insertAudioRecord(filename, inference.duration, inference.sample_rate);
      res.status(201).json({
        audio_id: audioId,
        filename,
        duration: inference.duration,
        sample_rate: inference.sample_rate,
        features: inference.features,
        visualizations: inference.visualizations,
      });
    } catch (err) {
      if (err instanceof AudioValidationError) {
        res.status(err.statusCode).json({ error: err.message });
        return;
      }
      res.status(500).json({ error: err instanceof Error ? err.message : 'Audio upload failed.' });
    }
  });

  // 5. GET /api/predictions
  router.get('/predictions', (req: Request, res: Response) => {
    const limit = Number(req.query.limit ?? 100);
    const emotion = typeof req.query.emotion === 'string' ? req.query.emotion : undefined;
    const modelName = typeof req.query.model_name === 'string' ? req.query.model_name : undefined;
    const predictions = listPredictions(Number.isFinite(limit) ? limit : 100, emotion, modelName);
    res.json({ predictions, total: predictions.length });
  });

  // 6. GET /api/predictions/:id
  router.get('/predictions/:id', (req: Request, res: Response) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: 'Invalid prediction ID.' });
      return;
    }
    const record = getPredictionById(id);
    if (!record) {
      res.status(404).json({ error: 'Prediction record not found.' });
      return;
    }
    res.json(record);
  });

  // 7. DELETE /api/predictions/:id
  router.delete('/predictions/:id', (req: Request, res: Response) => {
    const id = Number(req.params.id);
    if (!Number.isInteger(id) || id <= 0) {
      res.status(400).json({ error: 'Invalid prediction ID.' });
      return;
    }
    const deleted = deletePredictionById(id);
    if (!deleted) {
      res.status(404).json({ error: 'Prediction record not found.' });
      return;
    }
    res.json({ deleted: true, id });
  });

  // 8. DELETE /api/predictions (clear all user prediction history)
  router.delete('/predictions', (_req: Request, res: Response) => {
    const removed = clearAllPredictions();
    res.json({ deleted: true, removed });
  });

  // 9. GET /api/dashboard-stats
  router.get('/dashboard-stats', (_req: Request, res: Response) => {
    res.json(getDashboardStats());
  });

  // 10. GET /api/model-metrics
  router.get('/model-metrics', (_req: Request, res: Response) => {
    const metrics = getAllModelMetrics();
    const history = getTrainingHistory();
    res.json({
      metrics,
      history,
      loaded_models: getLoadedModelNames(),
    });
  });

  // 11. POST /api/train-model
  router.post('/train-model', (req: Request, res: Response) => {
    try {
      const requestedModelRaw = req.body?.model_name;
      const epochsRaw = Number(req.body?.epochs ?? 24);
      const epochs = Math.max(8, Math.min(40, Number.isFinite(epochsRaw) ? Math.round(epochsRaw) : 24));

      let targetModels: ModelName[] = [...MODEL_NAMES];
      if (typeof requestedModelRaw === 'string' && requestedModelRaw.toUpperCase() !== 'ALL') {
        const parsed = parseModelName(requestedModelRaw);
        if (!parsed) {
          res.status(400).json({ error: 'Invalid model_name. Expected CNN, LSTM, CNN-LSTM, or ALL.' });
          return;
        }
        targetModels = [parsed];
      }

      const start = performance.now();
      const { results, bestModel, datasetSummary } = trainAndEvaluateModels(targetModels, epochs);

      saveModelMetricsAndHistory(
        results.map((r) => r.metric),
        results.flatMap((r) => r.history)
      );

      const elapsedMs = Number((performance.now() - start).toFixed(1));
      res.json({
        status: 'completed',
        trained_models: targetModels,
        epochs,
        best_model: bestModel,
        dataset: datasetSummary,
        elapsed_ms: elapsedMs,
        metrics: getAllModelMetrics(),
        history: getTrainingHistory(),
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Model training failed.',
      });
    }
  });

  // 12. GET /api/dataset-stats
  router.get('/dataset-stats', (_req: Request, res: Response) => {
    try {
      const { stats } = scanDatasets(DATASETS_DIR);
      res.json(stats);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Dataset scan failed.' });
    }
  });

  // 13. POST /api/dataset/upload (upload labeled WAV files for RAVDESS / TESS / EMO-DB / Custom training)
  router.post('/dataset/upload', upload.array('files', 40), (req: Request, res: Response) => {
    try {
      const files = req.files as Express.Multer.File[] | undefined;
      if (!files || files.length === 0) {
        res.status(400).json({ error: 'Please select at least one .wav file to upload.' });
        return;
      }

      const folderLabel =
        typeof req.body?.emotion_label === 'string'
          ? req.body.emotion_label.trim().toLowerCase().replace(/[^a-z]/g, '')
          : '';
      const targetSubdir = folderLabel ? path.join('uploaded', folderLabel) : 'uploaded';
      const destDir = path.resolve(DATASETS_DIR, targetSubdir);
      const baseResolved = path.resolve(DATASETS_DIR);

      if (!destDir.startsWith(baseResolved + path.sep)) {
        res.status(400).json({ error: 'Invalid upload destination.' });
        return;
      }
      fs.mkdirSync(destDir, { recursive: true });

      const accepted: string[] = [];
      const rejected: { filename: string; reason: string }[] = [];

      for (const file of files) {
        const cleanName = sanitizeFilename(file.originalname);
        if (!cleanName.toLowerCase().endsWith('.wav')) {
          rejected.push({ filename: cleanName, reason: 'Only .wav files are supported for dataset ingestion.' });
          continue;
        }
        // Quick RIFF/WAVE magic header check
        if (
          file.buffer.length < 44 ||
          file.buffer.toString('ascii', 0, 4) !== 'RIFF' ||
          file.buffer.toString('ascii', 8, 12) !== 'WAVE'
        ) {
          rejected.push({ filename: cleanName, reason: 'Invalid RIFF/WAVE header.' });
          continue;
        }

        const outPath = path.resolve(destDir, cleanName);
        if (!outPath.startsWith(destDir + path.sep)) {
          rejected.push({ filename: cleanName, reason: 'Unsafe filename.' });
          continue;
        }

        fs.writeFileSync(outPath, file.buffer);
        accepted.push(cleanName);
      }

      const { stats } = scanDatasets(DATASETS_DIR);
      res.status(201).json({
        uploaded_count: accepted.length,
        accepted,
        rejected,
        stats,
      });
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Dataset upload failed.' });
    }
  });

  // 14. GET /api/dataset/sample?path=... (streams a real WAV sample from ml/datasets/ for playback)
  router.get('/dataset/sample', (req: Request, res: Response) => {
    const relPath = typeof req.query.path === 'string' ? req.query.path : '';
    const resolved = resolveSafeDatasetPath(relPath);
    if (!resolved || !fs.existsSync(resolved) || !resolved.toLowerCase().endsWith('.wav')) {
      res.status(404).json({ error: 'Sample WAV file not found.' });
      return;
    }
    res.setHeader('Content-Type', 'audio/wav');
    res.sendFile(resolved);
  });

  // Multer error handler
  router.use((err: unknown, _req: Request, res: Response, next: express.NextFunction) => {
    if (err instanceof multer.MulterError) {
      if (err.code === 'LIMIT_FILE_SIZE') {
        res.status(413).json({ error: 'Audio file exceeds the 15 MB maximum upload limit.' });
        return;
      }
      res.status(400).json({ error: `File upload error: ${err.message}` });
      return;
    }
    next(err);
  });

  return router;
}

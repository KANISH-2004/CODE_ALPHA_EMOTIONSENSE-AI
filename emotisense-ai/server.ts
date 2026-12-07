import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { ensureAcousticCalibrationCorpus } from './src/server/audio/corpus';
import {
  getAllModelMetrics,
  getDb,
  saveModelMetricsAndHistory,
} from './src/server/db/database';
import {
  DATASETS_DIR,
  loadSavedModelsFromDisk,
  trainAndEvaluateModels,
} from './src/server/ml/trainer';
import { createApiRouter } from './src/server/routes/api';

const PORT = Number(process.env.PORT ?? 3000);
const IS_PROD = process.env.NODE_ENV === 'production';

async function bootstrapMlAndDatabase(): Promise<void> {
  // Initialize SQLite tables
  getDb();

  // Ensure built-in acoustic calibration WAV corpus exists so users can train & test immediately
  ensureAcousticCalibrationCorpus(DATASETS_DIR);

  // Load any saved trained model artifacts from disk
  const loaded = loadSavedModelsFromDisk();
  const existingMetrics = getAllModelMetrics();

  // If any of the 3 models (CNN, LSTM, CNN-LSTM) haven't been trained yet, run real training now
  if (loaded.length < 3 || existingMetrics.length < 3) {
    console.log('[EMOTISENSE AI] Bootstrapping real CNN, LSTM, and CNN-LSTM model training on WAV corpus...');
    const t0 = performance.now();
    const { results, bestModel } = trainAndEvaluateModels(['CNN', 'LSTM', 'CNN-LSTM'], 24);
    saveModelMetricsAndHistory(
      results.map((r) => r.metric),
      results.flatMap((r) => r.history)
    );
    const ms = Math.round(performance.now() - t0);
    console.log(
      `[EMOTISENSE AI] Trained 3 real models in ${ms}ms. Best model: ${bestModel}. Artifacts saved to ml/saved_models/.`
    );
  } else {
    console.log(`[EMOTISENSE AI] Loaded trained model artifacts: ${loaded.join(', ')}`);
  }
}

async function startServer(): Promise<void> {
  await bootstrapMlAndDatabase();

  const app = express();
  app.use(express.json({ limit: '2mb' }));
  app.use(express.urlencoded({ extended: true }));

  // Mount REST API routes
  app.use('/api', createApiRouter());

  if (!IS_PROD) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[EMOTISENSE AI] Server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('[EMOTISENSE AI] Failed to start server:', err);
  process.exit(1);
});

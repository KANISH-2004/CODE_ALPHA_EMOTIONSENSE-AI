import React from 'react';
import { AlertCircle } from 'lucide-react';
import { EMOTION_META, PredictionResult } from '../shared/types';
import {
  ConfidenceBarChart,
  EnergyDistributionChart,
  HeatmapCanvas,
  WaveformPlot,
} from './AcousticVisualizers';

export const PredictionResultPanel: React.FC<{
  result: PredictionResult;
}> = ({ result }) => {
  const meta = EMOTION_META[result.predicted_emotion];
  const confidencePct = (result.confidence * 100).toFixed(1);

  return (
    <section className="space-y-6" aria-label="Emotion prediction results" data-testid="prediction-result">
      {/* Primary Result Summary + All-Class Softmax Confidence Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div
          className="lg:col-span-5 rounded-xl p-6 flex flex-col justify-between gap-6"
          style={{
            background: `linear-gradient(155deg, ${meta.bgTint} 0%, rgba(14,21,37,0.92) 72%)`,
            border: `1px solid ${meta.borderTint}`,
          }}
        >
          <div className="space-y-3">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Predicted vocal pattern</span>
              <span className="font-mono tabular-nums">Record #{result.id}</span>
            </div>

            <div className="flex items-baseline gap-3 flex-wrap">
              <h3
                className="text-4xl font-display font-bold tracking-tight"
                style={{ color: meta.color }}
              >
                {result.predicted_emotion}
              </h3>
              <span className="text-xl font-mono tabular-nums font-semibold text-slate-100">
                {confidencePct}%
              </span>
            </div>

            <p className="text-sm text-slate-300 leading-relaxed">{meta.acousticProfile}</p>
          </div>

          <dl className="grid grid-cols-2 gap-x-4 gap-y-4 pt-5 border-t border-slate-800/80 text-sm">
            <div>
              <dt className="text-xs text-slate-400">Model</dt>
              <dd className="font-mono font-medium text-slate-100 mt-0.5">{result.model_name}</dd>
            </div>
            <div>
              <dt className="text-xs text-slate-400">Processing time</dt>
              <dd className="font-mono tabular-nums font-medium text-slate-100 mt-0.5">
                {result.processing_time.toFixed(1)} ms
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-400">Audio duration</dt>
              <dd className="font-mono tabular-nums font-medium text-slate-100 mt-0.5">
                {result.duration.toFixed(2)} s
              </dd>
            </div>
            <div>
              <dt className="text-xs text-slate-400">Sample rate</dt>
              <dd className="font-mono tabular-nums font-medium text-slate-100 mt-0.5">
                {result.sample_rate.toLocaleString()} Hz
              </dd>
            </div>
          </dl>

          <div className="flex items-start gap-2.5 pt-4 border-t border-slate-800/70 text-xs text-slate-400 leading-relaxed">
            <AlertCircle className="w-4 h-4 shrink-0 text-slate-400 mt-0.5" aria-hidden="true" />
            <span>{result.disclaimer}</span>
          </div>
        </div>

        <div className="lg:col-span-7 glass-panel rounded-xl p-6 flex flex-col justify-between gap-4">
          <div className="flex items-baseline justify-between gap-4 flex-wrap">
            <div>
              <h3 className="text-base font-display font-semibold text-slate-100">
                Class Probability Distribution
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Uncalibrated softmax scores across all 8 acoustic emotion classes
              </p>
            </div>
            <span className="text-xs font-mono text-slate-400 truncate max-w-[220px]">
              {result.filename}
            </span>
          </div>

          <ConfidenceBarChart probabilities={result.probabilities} />
        </div>
      </div>

      {/* Extracted Audio Signal Visualizations */}
      <div className="glass-panel rounded-xl p-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-4 border-b border-slate-800/80">
          <div>
            <h3 className="text-base font-display font-semibold text-slate-100">
              Audio Signal &amp; Spectral Feature Analysis
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Real DSP features extracted at 22,050 Hz mono before neural network inference
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs font-mono tabular-nums text-slate-400">
            <span>Centroid: {result.features.spectralCentroidHz.toFixed(0)} Hz</span>
            <span aria-hidden="true">·</span>
            <span>Rolloff: {result.features.spectralRolloffHz.toFixed(0)} Hz</span>
            <span aria-hidden="true">·</span>
            <span>SNR: {result.features.estimatedSnrDb.toFixed(1)} dB</span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <div>
                <h4 className="text-sm font-semibold text-slate-100">Normalized Audio Waveform</h4>
                <p className="text-xs text-slate-400">Peak-normalized 3.0s temporal envelope</p>
              </div>
              <span className="text-xs font-mono tabular-nums text-slate-400">
                Silence {(result.features.silenceRatio * 100).toFixed(0)}%
              </span>
            </div>
            <WaveformPlot
              waveform={result.visualizations.waveform}
              accentColor={meta.color}
              height={164}
            />
          </div>

          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <div>
                <h4 className="text-sm font-semibold text-slate-100">
                  Energy &amp; Zero-Crossing Contour
                </h4>
                <p className="text-xs text-slate-400">Frame-wise RMS energy and ZCR trajectory</p>
              </div>
              <span className="text-xs font-mono tabular-nums text-slate-400">
                Mean RMS {result.features.rmsEnergy.toFixed(3)} · ZCR{' '}
                {result.features.zeroCrossingRate.toFixed(3)}
              </span>
            </div>
            <EnergyDistributionChart data={result.visualizations.energyContour} />
          </div>

          <HeatmapCanvas
            matrix={result.visualizations.mfccHeatmap}
            title="MFCC Heatmap (13 Coefficients)"
            yAxisLabel="Cepstral coefficients C0–C12 across 32 frames (band-normalized)"
            unitLabel="cep"
            testId="mfcc-heatmap"
            perRowScale
          />

          <HeatmapCanvas
            matrix={result.visualizations.melSpectrogram}
            title="Log-Mel Spectrogram (32 Bands)"
            yAxisLabel="50 Hz – 8,000 Hz perceptual Mel frequency scale"
            unitLabel="dB"
            testId="mel-spectrogram"
          />
        </div>
      </div>
    </section>
  );
};

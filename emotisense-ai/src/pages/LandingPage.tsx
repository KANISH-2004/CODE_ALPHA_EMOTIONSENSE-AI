import React, { useState } from 'react';
import { ArrowRight, AudioWaveform, Cpu, Database, Mic, ShieldAlert } from 'lucide-react';
import { EMOTION_META, EMOTIONS } from '../shared/types';

export type AppPage =
  | 'landing'
  | 'dashboard'
  | 'live'
  | 'upload'
  | 'analytics'
  | 'models'
  | 'dataset'
  | 'about';

export const LandingPage: React.FC<{
  onNavigate: (page: AppPage) => void;
}> = ({ onNavigate }) => {
  const [imgFailed, setImgFailed] = useState(false);

  return (
    <div className="min-h-screen bg-[#070B14] text-slate-100 flex flex-col">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 border-b border-slate-800/70 bg-[#070B14]/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => onNavigate('landing')}
            className="text-lg font-display font-bold tracking-tight text-white whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400 rounded"
          >
            EMOTISENSE AI
          </button>

          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-300"
          >
            <button
              type="button"
              onClick={() => onNavigate('dashboard')}
              className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Dashboard
            </button>
            <button
              type="button"
              onClick={() => onNavigate('live')}
              className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Live Lab
            </button>
            <button
              type="button"
              onClick={() => onNavigate('upload')}
              className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Audio Upload
            </button>
            <button
              type="button"
              onClick={() => onNavigate('models')}
              className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Models
            </button>
            <button
              type="button"
              onClick={() => onNavigate('about')}
              className="hover:text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              About
            </button>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => onNavigate('dashboard')}
              className="px-4 py-2 text-sm font-medium text-white rounded-lg bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 transition-all whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
            >
              Get Started
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1">
        {/* Hero Split */}
        <section className="max-w-7xl mx-auto px-6 pt-14 pb-12 lg:pt-20 lg:pb-16">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-stretch">
            <div className="lg:col-span-6 flex flex-col justify-center space-y-6">
              <p className="text-sm font-medium text-indigo-300">
                Speech Emotion Recognition &amp; Acoustic Prosody Lab
              </p>
              <h1 className="font-display font-bold text-4xl sm:text-5xl lg:text-[3.35rem] leading-[1.08] tracking-tight text-white [text-wrap:balance]">
                Decode vocal emotion patterns from raw speech audio.
              </h1>
              <p className="text-base sm:text-lg text-slate-300 leading-relaxed max-w-xl">
                EMOTISENSE AI combines real-time digital signal processing, 8-family spectral
                feature extraction, and trained CNN, LSTM, and CNN-LSTM neural networks to classify
                prosodic cues across eight emotion categories.
              </p>

              <div className="flex flex-wrap items-center gap-4 pt-2">
                <button
                  type="button"
                  onClick={() => onNavigate('dashboard')}
                  className="inline-flex items-center gap-2 px-6 py-3 rounded-lg text-sm font-semibold text-white bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 transition-all whitespace-nowrap cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
                >
                  <span>Open Dashboard</span>
                  <ArrowRight className="w-4 h-4" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('live')}
                  className="inline-flex items-center gap-2 px-5 py-3 rounded-lg text-sm font-medium text-slate-200 bg-[#0E1525] border border-slate-700/80 hover:border-slate-500 hover:text-white transition-colors whitespace-nowrap cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
                >
                  <Mic className="w-4 h-4 text-indigo-400" aria-hidden="true" />
                  <span>Live Voice Detection</span>
                </button>
              </div>
            </div>

            <div className="lg:col-span-6 flex">
              <div className="relative w-full min-h-[300px] lg:min-h-[400px] rounded-2xl overflow-hidden border border-slate-800/90 bg-[#0B1120]">
                {!imgFailed ? (
                  <img
                    src="/src/assets/images/hero_acoustic_field_1796628407102.jpg"
                    alt="Three-dimensional Mel-frequency acoustic spectrogram topography in a dark signal processing laboratory"
                    referrerPolicy="no-referrer"
                    onError={() => setImgFailed(true)}
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <div className="w-full h-full bg-gradient-to-br from-indigo-950 via-[#0B1120] to-blue-950 flex flex-col items-center justify-center p-8 text-center">
                    <AudioWaveform className="w-12 h-12 text-indigo-400 mb-3" />
                    <p className="text-sm text-slate-300">
                      Mel-Frequency Spectral Topography · 22,050 Hz Mono DSP
                    </p>
                  </div>
                )}
                <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#070B14]/90 via-[#070B14]/45 to-transparent p-6">
                  <p className="text-xs font-mono text-slate-300 tabular-nums">
                    22,050 Hz Mono · 13 MFCCs · 40 Mel Bands · 12 Chroma Bins · 6 Spectral Contrast Bands
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Full-Width 4-Column Capabilities Strip */}
        <section className="max-w-7xl mx-auto px-6 pb-16">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
            <div className="glass-panel rounded-xl p-6 space-y-2.5">
              <AudioWaveform className="w-5 h-5 text-indigo-400" aria-hidden="true" />
              <h2 className="text-base font-display font-semibold text-white">
                Real Audio DSP Pipeline
              </h2>
              <p className="text-sm text-slate-400 leading-relaxed">
                RIFF/WAVE decoding, resampling, SNR &amp; silence trimming, Radix-2 FFT, MFCC,
                Mel-spectrogram, Chroma, and RMS feature extraction.
              </p>
            </div>
            <div className="glass-panel rounded-xl p-6 space-y-2.5">
              <Cpu className="w-5 h-5 text-blue-400" aria-hidden="true" />
              <h2 className="text-base font-display font-semibold text-white">
                CNN, LSTM &amp; CNN-LSTM
              </h2>
              <p className="text-sm text-slate-400 leading-relaxed">
                Train, benchmark, and compare three neural architectures with saved model artifacts,
                epoch curves, and confusion matrices.
              </p>
            </div>
            <div className="glass-panel rounded-xl p-6 space-y-2.5">
              <Database className="w-5 h-5 text-cyan-400" aria-hidden="true" />
              <h2 className="text-base font-display font-semibold text-white">
                RAVDESS, TESS &amp; EMO-DB
              </h2>
              <p className="text-sm text-slate-400 leading-relaxed">
                Automatic filename metadata parsing, audio validation, inverse-frequency class
                weighting, and speaker-disjoint train/val/test splits.
              </p>
            </div>
            <div className="glass-panel rounded-xl p-6 space-y-2.5">
              <Mic className="w-5 h-5 text-purple-400" aria-hidden="true" />
              <h2 className="text-base font-display font-semibold text-white">
                Live &amp; File Inference
              </h2>
              <p className="text-sm text-slate-400 leading-relaxed">
                Record directly via Web Audio API or upload WAV files with SQLite prediction history
                and privacy-first non-persistent mic capture.
              </p>
            </div>
          </div>
        </section>

        {/* Supported 8-Class Emotion Taxonomy */}
        <section className="max-w-7xl mx-auto px-6 pb-20">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-6">
            <div>
              <h2 className="text-2xl font-display font-bold text-white">
                Eight Recognized Vocal Emotion Classes
              </h2>
              <p className="text-sm text-slate-400 mt-1">
                Each class maps acoustic prosody patterns across pitch, energy, spectral tilt, and cadence.
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('upload')}
              className="text-sm font-medium text-indigo-400 hover:text-indigo-300 transition-colors whitespace-nowrap cursor-pointer"
            >
              Test with audio samples &rarr;
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {EMOTIONS.map((emo) => {
              const m = EMOTION_META[emo];
              return (
                <div
                  key={emo}
                  className="rounded-xl p-5 bg-[#0E1525] border border-slate-800/80 space-y-2"
                >
                  <div className="flex items-center justify-between">
                    <span
                      className="text-base font-display font-semibold"
                      style={{ color: m.color }}
                    >
                      {m.name}
                    </span>
                    <span
                      className="w-3 h-3 rounded-sm"
                      style={{ backgroundColor: m.color }}
                      aria-hidden="true"
                    />
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">{m.acousticProfile}</p>
                </div>
              );
            })}
          </div>
        </section>
      </main>

      {/* Quiet Scientific Disclaimer Footer */}
      <footer className="border-t border-slate-800/70 bg-[#050810]">
        <div className="max-w-7xl mx-auto px-6 py-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-4 text-xs text-slate-400">
          <div className="flex items-start gap-2.5 max-w-2xl">
            <ShieldAlert className="w-4 h-4 shrink-0 text-slate-500 mt-0.5" aria-hidden="true" />
            <p>
              EMOTISENSE AI recognizes acoustic vocal patterns associated with emotions in speech
              audio. It does not claim scientific certainty regarding a person&apos;s internal
              emotional state.
            </p>
          </div>
          <p className="text-slate-500 whitespace-nowrap">EMOTISENSE AI · Speech Emotion Recognition</p>
        </div>
      </footer>
    </div>
  );
};

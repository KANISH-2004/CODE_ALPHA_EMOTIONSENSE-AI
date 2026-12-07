import React, { useEffect, useRef, useState } from 'react';
import { Info, Loader2, Mic, RotateCcw, Send, Square } from 'lucide-react';
import { PredictionResultPanel } from '../components/PredictionResultPanel';
import { predictLiveRecording } from '../services/api';
import { MODEL_NAMES, ModelName, PredictionResult } from '../shared/types';
import { ensureWavBlob } from '../utils/audioWav';

export const LiveDetectionPage: React.FC = () => {
  const [selectedModel, setSelectedModel] = useState<ModelName>('CNN-LSTM');
  const [saveAudioMetadata, setSaveAudioMetadata] = useState(false);
  const [recording, setRecording] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const timerRef = useRef<number | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const startTimeRef = useRef<number>(0);

  const drawIdleWave = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 720;
    const h = 148;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
  };

  useEffect(() => {
    drawIdleWave();
    return () => {
      stopStreams();
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const stopStreams = () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
  };

  const renderLiveWaveform = () => {
    const canvas = canvasRef.current;
    const analyser = analyserRef.current;
    if (!canvas || !analyser) return;

    const bufferLength = analyser.fftSize;
    const dataArray = new Uint8Array(bufferLength);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 720;
    const h = 148;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const tick = () => {
      analyser.getByteTimeDomainData(dataArray);
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();

      const grad = ctx.createLinearGradient(0, 0, w, 0);
      grad.addColorStop(0, '#818CF8');
      grad.addColorStop(0.5, '#38BDF8');
      grad.addColorStop(1, '#A855F7');

      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      const sliceWidth = w / bufferLength;
      let x = 0;
      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * h) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.stroke();
      ctx.restore();

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
  };

  const handleStartRecording = async () => {
    setError(null);
    setResult(null);
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl);
      setAudioUrl(null);
    }
    setAudioBlob(null);
    chunksRef.current = [];

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setError('Microphone capture is not supported in this browser context.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      });
      streamRef.current = stream;

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);
      analyserRef.current = analyser;

      const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : '';
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
      };

      recorder.onstop = async () => {
        stopStreams();
        drawIdleWave();
        const rawBlob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' });
        try {
          const wavBlob = await ensureWavBlob(rawBlob);
          setAudioBlob(wavBlob);
          setAudioUrl(URL.createObjectURL(wavBlob));
        } catch (convErr) {
          setError(
            convErr instanceof Error
              ? `Could not convert recording to WAV: ${convErr.message}`
              : 'Could not decode microphone recording.'
          );
        }
      };

      recorder.start(100);
      startTimeRef.current = Date.now();
      setElapsedMs(0);
      setRecording(true);
      renderLiveWaveform();

      timerRef.current = window.setInterval(() => {
        const diff = Date.now() - startTimeRef.current;
        setElapsedMs(diff);
        if (diff >= 15000) {
          // Auto-stop cleanly at 15s
          handleStopRecording();
        }
      }, 100);
    } catch (err) {
      stopStreams();
      setRecording(false);
      setError(
        err instanceof Error
          ? `Microphone permission denied or unavailable: ${err.message}`
          : 'Unable to access microphone. Please allow microphone permissions in your browser.'
      );
    }
  };

  const handleStopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
    setRecording(false);
  };

  const handleClear = () => {
    if (recording) handleStopRecording();
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(null);
    setAudioBlob(null);
    setElapsedMs(0);
    setResult(null);
    setError(null);
    drawIdleWave();
  };

  const handleAnalyze = async () => {
    if (!audioBlob) return;
    setAnalyzing(true);
    setError(null);
    try {
      const prediction = await predictLiveRecording(audioBlob, selectedModel, saveAudioMetadata);
      setResult(prediction);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction request failed.');
    } finally {
      setAnalyzing(false);
    }
  };

  const formattedTimer = (() => {
    const totalSec = elapsedMs / 1000;
    const mins = Math.floor(totalSec / 60);
    const secs = Math.floor(totalSec % 60);
    const tenths = Math.floor((elapsedMs % 1000) / 100);
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`;
  })();

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-display font-bold text-white">Live Voice Emotion Detection</h1>
          <p className="text-sm text-slate-400 mt-0.5">
            Capture speech through your microphone, encode to 16-bit PCM WAV, extract MFCC &amp;
            spectral features, and run backend deep learning inference.
          </p>
        </div>

        {/* Model Selector Segmented Control */}
        <div
          className="inline-flex items-center gap-1 p-1 rounded-lg bg-[#0E1525] border border-slate-800"
          role="group"
          aria-label="Select neural network model"
        >
          {MODEL_NAMES.map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setSelectedModel(m)}
              className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                selectedModel === m
                  ? 'bg-indigo-600 text-white'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      {/* Mode Transparency Notice */}
      <div className="rounded-xl p-4 bg-[#0E1525] border border-slate-800/90 flex items-start gap-3 text-xs text-slate-300 leading-relaxed">
        <Info className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" aria-hidden="true" />
        <p>
          <strong className="text-slate-100">Record-and-Analyze Mode:</strong> This tool records a
          complete utterance (0.5–15 seconds) and sends the converted WAV buffer to{' '}
          <span className="font-mono text-indigo-300">POST /api/predict/live</span> after you press
          Stop. It does not perform continuous streaming inference, and raw microphone audio is not
          stored permanently on the server by default.
        </p>
      </div>

      {/* Recording Studio Panel */}
      <div className="glass-panel rounded-xl p-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <span
              className="text-3xl font-mono tabular-nums font-bold text-white"
              data-testid="recording-timer"
            >
              {formattedTimer}
            </span>
            <span className="text-xs font-medium text-slate-400">
              {recording
                ? 'Recording microphone audio...'
                : audioBlob
                  ? 'Recording ready for playback and analysis'
                  : 'Ready to record (max 15s)'}
            </span>
          </div>

          <label className="inline-flex items-center gap-2 text-xs text-slate-400 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={saveAudioMetadata}
              onChange={(e) => setSaveAudioMetadata(e.target.checked)}
              className="rounded border-slate-600 bg-slate-900 text-indigo-500 focus:ring-indigo-500"
            />
            <span>Save audio metadata record (off by default)</span>
          </label>
        </div>

        {/* Live Web Audio Waveform Canvas */}
        <canvas
          ref={canvasRef}
          style={{ height: 148 }}
          data-testid="live-waveform-canvas"
          className="w-full rounded-xl bg-[#090F1D] border border-slate-800/90 block"
        />

        {/* Controls Bar */}
        <div className="flex flex-wrap items-center gap-3">
          {!recording ? (
            <button
              type="button"
              onClick={handleStartRecording}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-semibold text-white bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 transition-all cursor-pointer whitespace-nowrap"
            >
              <Mic className="w-4 h-4" aria-hidden="true" />
              <span>Start Recording</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={handleStopRecording}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-semibold text-white bg-red-600 hover:bg-red-500 transition-colors cursor-pointer whitespace-nowrap"
            >
              <Square className="w-4 h-4" aria-hidden="true" />
              <span>Stop Recording</span>
            </button>
          )}

          <button
            type="button"
            disabled={!audioBlob || recording || analyzing}
            onClick={handleAnalyze}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg text-sm font-semibold text-white bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer whitespace-nowrap"
          >
            {analyzing ? (
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
            ) : (
              <Send className="w-4 h-4" aria-hidden="true" />
            )}
            <span>{analyzing ? 'Extracting Features & Predicting...' : 'Analyze Recording'}</span>
          </button>

          <button
            type="button"
            disabled={!audioBlob && !recording && !result}
            onClick={handleClear}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-medium text-slate-300 bg-[#0E1525] border border-slate-700/80 hover:text-white hover:border-slate-500 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="w-4 h-4" aria-hidden="true" />
            <span>Clear Recording</span>
          </button>
        </div>

        {/* Playback preview when recorded */}
        {audioUrl && !recording && (
          <div className="pt-4 border-t border-slate-800/80 space-y-2">
            <p className="text-xs text-slate-400">Recorded WAV Playback</p>
            <audio controls src={audioUrl} className="w-full h-10" />
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="rounded-lg p-3.5 bg-red-500/10 border border-red-500/30 text-sm text-red-300"
          >
            {error}
          </div>
        )}
      </div>

      {result && <PredictionResultPanel result={result} />}
    </div>
  );
};

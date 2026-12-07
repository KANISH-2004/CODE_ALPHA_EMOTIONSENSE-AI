export const EMOTIONS = [
  'Happy',
  'Sad',
  'Angry',
  'Neutral',
  'Fearful',
  'Disgust',
  'Surprised',
  'Calm',
] as const;

export type EmotionClass = (typeof EMOTIONS)[number];

export const MODEL_NAMES = ['CNN', 'LSTM', 'CNN-LSTM'] as const;
export type ModelName = (typeof MODEL_NAMES)[number];

export interface EmotionMeta {
  name: EmotionClass;
  color: string;
  bgTint: string;
  borderTint: string;
  textClass: string;
  acousticProfile: string;
}

export const EMOTION_META: Record<EmotionClass, EmotionMeta> = {
  Happy: {
    name: 'Happy',
    color: '#FACC15',
    bgTint: 'rgba(250, 204, 21, 0.10)',
    borderTint: 'rgba(250, 204, 21, 0.32)',
    textClass: 'text-yellow-400',
    acousticProfile: 'Elevated F0 pitch, bright spectral centroid, lively rhythmic modulation',
  },
  Sad: {
    name: 'Sad',
    color: '#3B82F6',
    bgTint: 'rgba(59, 130, 246, 0.10)',
    borderTint: 'rgba(59, 130, 246, 0.32)',
    textClass: 'text-blue-400',
    acousticProfile: 'Lower pitch contour, subdued RMS energy, slower prosodic cadence',
  },
  Angry: {
    name: 'Angry',
    color: '#EF4444',
    bgTint: 'rgba(239, 68, 68, 0.10)',
    borderTint: 'rgba(239, 68, 68, 0.32)',
    textClass: 'text-red-400',
    acousticProfile: 'High vocal intensity, strong upper-band harmonic energy, steep onsets',
  },
  Neutral: {
    name: 'Neutral',
    color: '#94A3B8',
    bgTint: 'rgba(148, 163, 184, 0.10)',
    borderTint: 'rgba(148, 163, 184, 0.30)',
    textClass: 'text-slate-300',
    acousticProfile: 'Balanced formant distribution, steady pitch variance, moderate RMS',
  },
  Fearful: {
    name: 'Fearful',
    color: '#A855F7',
    bgTint: 'rgba(168, 85, 247, 0.10)',
    borderTint: 'rgba(168, 85, 247, 0.32)',
    textClass: 'text-purple-400',
    acousticProfile: 'High pitch tremor, elevated zero-crossing rate, tense spectral profile',
  },
  Disgust: {
    name: 'Disgust',
    color: '#22C55E',
    bgTint: 'rgba(34, 197, 94, 0.10)',
    borderTint: 'rgba(34, 197, 94, 0.32)',
    textClass: 'text-green-400',
    acousticProfile: 'Lowered spectral rolloff, constricted mid-band formants, rough timbre',
  },
  Surprised: {
    name: 'Surprised',
    color: '#F97316',
    bgTint: 'rgba(249, 115, 22, 0.10)',
    borderTint: 'rgba(249, 115, 22, 0.32)',
    textClass: 'text-orange-400',
    acousticProfile: 'Sharp pitch rise, rapid energy transient, wide spectral bandwidth',
  },
  Calm: {
    name: 'Calm',
    color: '#06B6D4',
    bgTint: 'rgba(6, 182, 212, 0.10)',
    borderTint: 'rgba(6, 182, 212, 0.32)',
    textClass: 'text-cyan-400',
    acousticProfile: 'Smooth low-jitter harmonics, gentle envelope, low spectral contrast',
  },
};

export interface FeatureSummary {
  mfccMean: number[];
  chromaMean: number[];
  spectralCentroidHz: number;
  spectralRolloffHz: number;
  zeroCrossingRate: number;
  rmsEnergy: number;
  spectralContrastMean: number[];
  estimatedSnrDb: number;
  silenceRatio: number;
}

export interface AudioVisualizations {
  waveform: number[];
  mfccHeatmap: number[][]; // [13][frames]
  melSpectrogram: number[][]; // [32][frames]
  energyContour: { timeSec: number; rms: number; zcr: number }[];
}

export interface ClassProbability {
  emotion: EmotionClass;
  probability: number;
}

export interface PredictionResult {
  id: number;
  audio_id: number | null;
  filename: string;
  predicted_emotion: EmotionClass;
  confidence: number;
  probabilities: ClassProbability[];
  model_name: ModelName;
  duration: number;
  sample_rate: number;
  processing_time: number; // ms
  source_type: 'upload' | 'live' | 'sample';
  stored_audio: boolean;
  created_at: string;
  features: FeatureSummary;
  visualizations: AudioVisualizations;
  disclaimer: string;
}

export interface PredictionRecord {
  id: number;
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
  created_at: string;
  features?: FeatureSummary;
}

export interface PerClassMetric {
  emotion: EmotionClass;
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface ModelMetricRecord {
  id: number;
  model_name: ModelName;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  confusion_matrix: number[][];
  per_class: PerClassMetric[];
  dataset_name: string;
  sample_count: number;
  is_best: boolean;
  trained_at: string;
}

export interface TrainingEpochRecord {
  id?: number;
  model_name: ModelName;
  epoch: number;
  training_accuracy: number;
  validation_accuracy: number;
  training_loss: number;
  validation_loss: number;
}

export interface DatasetFileSummary {
  filename: string;
  relativePath: string;
  format: 'RAVDESS' | 'TESS' | 'EMO-DB' | 'Acoustic Calibration' | 'Custom';
  emotion: EmotionClass;
  speakerId: string;
  duration: number;
  sampleRate: number;
  valid: boolean;
  error?: string;
}

export interface DatasetStats {
  totalFiles: number;
  validFiles: number;
  invalidFiles: number;
  totalDurationSec: number;
  uniqueSpeakers: number;
  speakerIsolatedSplit: boolean;
  splits: {
    train: number;
    validation: number;
    test: number;
  };
  formats: Record<string, number>;
  emotionDistribution: { emotion: EmotionClass; count: number; classWeight: number }[];
  imbalanceRatio: number;
  invalidDetails: { filename: string; error: string }[];
  sampleFiles: DatasetFileSummary[];
  lastScannedAt: string;
}

export interface DashboardStats {
  totalPredictions: number;
  totalAudioRecords: number;
  bestModel: ModelName;
  bestModelAccuracy: number;
  avgConfidence: number;
  avgProcessingTimeMs: number;
  emotionDistribution: { emotion: EmotionClass; count: number }[];
  modelUsage: { model_name: ModelName; count: number; avg_confidence: number }[];
  recentPredictions: PredictionRecord[];
  dailyTrend: { date: string; count: number; avgConfidence: number }[];
}

import fs from 'fs';
import path from 'path';
import { DatasetFileSummary, DatasetStats, EMOTIONS, EmotionClass } from '../../shared/types';
import { decodeWavBuffer } from '../audio/wav';
import { MIN_DURATION_SEC, MAX_DURATION_SEC } from '../audio/preprocessing';

export interface ParsedLabelInfo {
  emotion: EmotionClass;
  speakerId: string;
  format: 'RAVDESS' | 'TESS' | 'EMO-DB' | 'Acoustic Calibration' | 'Custom';
}

const RAVDESS_EMOTION_MAP: Record<string, EmotionClass> = {
  '01': 'Neutral',
  '02': 'Calm',
  '03': 'Happy',
  '04': 'Sad',
  '05': 'Angry',
  '06': 'Fearful',
  '07': 'Disgust',
  '08': 'Surprised',
};

const EMODB_EMOTION_MAP: Record<string, EmotionClass> = {
  W: 'Angry',     // Wut
  L: 'Calm',      // Langeweile (mapped to Calm/low arousal)
  E: 'Disgust',   // Ekel
  A: 'Fearful',   // Angst
  F: 'Happy',     // Freude
  T: 'Sad',       // Trauer
  N: 'Neutral',   // Neutral
};

const TESS_KEYWORD_MAP: Record<string, EmotionClass> = {
  happy: 'Happy',
  sad: 'Sad',
  angry: 'Angry',
  neutral: 'Neutral',
  fear: 'Fearful',
  fearful: 'Fearful',
  disgust: 'Disgust',
  ps: 'Surprised',
  pleasant_surprise: 'Surprised',
  surprised: 'Surprised',
  surprise: 'Surprised',
  calm: 'Calm',
};

/**
 * Automatically extracts emotion label, speaker ID, and dataset format from
 * RAVDESS, TESS, EMO-DB, Acoustic Calibration, or custom folder/filename conventions.
 */
export function parseAudioMetadataFromPath(filePath: string): ParsedLabelInfo | null {
  const baseName = path.basename(filePath, path.extname(filePath));
  const parentDir = path.basename(path.dirname(filePath)).toLowerCase();

  // 1. RAVDESS format: 03-01-05-01-02-01-12.wav
  // Fields: modality-channel-emotion-intensity-statement-repetition-actor
  const ravdessMatch = baseName.match(/^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})$/);
  if (ravdessMatch) {
    const emoCode = ravdessMatch[3];
    const actorCode = ravdessMatch[7];
    const emotion = RAVDESS_EMOTION_MAP[emoCode];
    if (emotion) {
      return {
        emotion,
        speakerId: `RAVDESS_ACTOR_${actorCode}`,
        format: 'RAVDESS',
      };
    }
  }

  // 2. EMO-DB format: 03a01Fa.wav (2-digit speaker + 3-char sentence + 1-letter emotion + version)
  const emodbMatch = baseName.match(/^(\d{2})[a-z]\d{2}([WLEAFTN])[a-z]?$/i);
  if (emodbMatch) {
    const speaker = emodbMatch[1];
    const emoChar = emodbMatch[2].toUpperCase();
    const emotion = EMODB_EMOTION_MAP[emoChar];
    if (emotion) {
      return {
        emotion,
        speakerId: `EMODB_SPK_${speaker}`,
        format: 'EMO-DB',
      };
    }
  }

  // 3. TESS format: OAF_back_happy.wav or YAF_boat_ps.wav
  const tessMatch = baseName.match(/^(OAF|YAF)_([a-z]+)_([a-z_]+)$/i);
  if (tessMatch) {
    const speaker = tessMatch[1].toUpperCase();
    const emoKey = tessMatch[3].toLowerCase();
    const emotion = TESS_KEYWORD_MAP[emoKey];
    if (emotion) {
      return {
        emotion,
        speakerId: `TESS_${speaker}`,
        format: 'TESS',
      };
    }
  }

  // 4. Built-in Acoustic Calibration format: cal_happy_SPK01_01.wav
  const calMatch = baseName.match(/^cal_([a-z]+)_(SPK\d+)_\d+$/i);
  if (calMatch) {
    const emoKey = calMatch[1].toLowerCase();
    const emotion = TESS_KEYWORD_MAP[emoKey];
    if (emotion) {
      return {
        emotion,
        speakerId: `CAL_${calMatch[2].toUpperCase()}`,
        format: 'Acoustic Calibration',
      };
    }
  }

  // 5. Custom filename or parent folder matching one of the 8 emotion names
  const lowerName = baseName.toLowerCase();
  const speakerMatch = baseName.match(/(?:spk|speaker|actor|user)[_-]?(\w+)/i);
  const inferredSpeaker = speakerMatch ? `CUSTOM_${speakerMatch[1].toUpperCase()}` : `CUSTOM_${baseName.slice(0, 8)}`;

  for (const [key, emotion] of Object.entries(TESS_KEYWORD_MAP)) {
    if (key === 'ps') continue;
    if (
      lowerName.includes(key) ||
      parentDir === key ||
      parentDir.includes(key)
    ) {
      return {
        emotion,
        speakerId: inferredSpeaker,
        format: 'Custom',
      };
    }
  }

  return null;
}

export interface ValidatedDatasetItem extends DatasetFileSummary {
  fullPath: string;
  labelIndex: number;
}

export interface DatasetSplitResult {
  train: ValidatedDatasetItem[];
  validation: ValidatedDatasetItem[];
  test: ValidatedDatasetItem[];
  speakerIsolated: boolean;
}

/**
 * Recursively walks a directory to collect all .wav files.
 */
function walkWavFiles(dir: string): string[] {
  if (!fs.existsSync(dir)) return [];
  const results: string[] = [];
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkWavFiles(full));
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith('.wav')) {
      results.push(full);
    }
  }
  return results.sort();
}

/**
 * Splits validated dataset items into train (70%), validation (15%), and test (15%).
 * Separates speakers across splits whenever >= 3 distinct speakers exist to prevent speaker leakage.
 */
export function splitDatasetSpeakerDisjoint(items: ValidatedDatasetItem[]): DatasetSplitResult {
  const speakerGroups = new Map<string, ValidatedDatasetItem[]>();
  for (const item of items) {
    const group = speakerGroups.get(item.speakerId) ?? [];
    group.push(item);
    speakerGroups.set(item.speakerId, group);
  }

  const speakers = Array.from(speakerGroups.keys()).sort();

  // Speaker-disjoint split when at least 4 speakers exist
  if (speakers.length >= 4) {
    const train: ValidatedDatasetItem[] = [];
    const validation: ValidatedDatasetItem[] = [];
    const test: ValidatedDatasetItem[] = [];

    const numTestSpeakers = Math.max(1, Math.round(speakers.length * 0.17));
    const numValSpeakers = Math.max(1, Math.round(speakers.length * 0.17));

    // Deterministic spread across speaker list
    const testSpeakers = new Set<string>();
    const valSpeakers = new Set<string>();

    for (let i = 0; i < numTestSpeakers; i++) {
      const idx = Math.floor(((i + 0.5) * speakers.length) / numTestSpeakers);
      testSpeakers.add(speakers[idx]);
    }

    const remaining = speakers.filter((s) => !testSpeakers.has(s));
    for (let i = 0; i < numValSpeakers && i < remaining.length; i++) {
      const idx = Math.floor(((i + 0.5) * remaining.length) / numValSpeakers);
      valSpeakers.add(remaining[idx]);
    }

    for (const spk of speakers) {
      const spkItems = speakerGroups.get(spk) ?? [];
      if (testSpeakers.has(spk)) {
        test.push(...spkItems);
      } else if (valSpeakers.has(spk)) {
        validation.push(...spkItems);
      } else {
        train.push(...spkItems);
      }
    }

    if (train.length > 0 && validation.length > 0 && test.length > 0) {
      return { train, validation, test, speakerIsolated: true };
    }
  }

  // Fallback stratified split per emotion if fewer than 4 distinct speakers
  const train: ValidatedDatasetItem[] = [];
  const validation: ValidatedDatasetItem[] = [];
  const test: ValidatedDatasetItem[] = [];

  for (const emotion of EMOTIONS) {
    const classItems = items.filter((i) => i.emotion === emotion);
    classItems.forEach((item, idx) => {
      const mod = idx % 10;
      if (mod === 8) validation.push(item);
      else if (mod === 9) test.push(item);
      else train.push(item);
    });
  }

  return { train, validation, test, speakerIsolated: false };
}

/**
 * Computes inverse-frequency balanced class weights to handle class imbalance.
 */
export function computeClassWeights(counts: Record<EmotionClass, number>): number[] {
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const activeClasses = Object.values(counts).filter((c) => c > 0).length || 1;
  return EMOTIONS.map((emo) => {
    const count = counts[emo] ?? 0;
    if (count === 0) return 1.0;
    return Number((total / (activeClasses * count)).toFixed(3));
  });
}

/**
 * Scans datasetsRoot, validates all WAV files, parses labels/speakers, and returns
 * both full validated items and aggregate DatasetStats.
 */
export function scanDatasets(datasetsRoot: string): {
  items: ValidatedDatasetItem[];
  splits: DatasetSplitResult;
  classWeights: number[];
  stats: DatasetStats;
} {
  const wavFiles = walkWavFiles(datasetsRoot);
  const validItems: ValidatedDatasetItem[] = [];
  const invalidDetails: { filename: string; error: string }[] = [];
  const formats: Record<string, number> = {};
  const emotionCounts: Record<EmotionClass, number> = {
    Happy: 0,
    Sad: 0,
    Angry: 0,
    Neutral: 0,
    Fearful: 0,
    Disgust: 0,
    Surprised: 0,
    Calm: 0,
  };

  let totalDurationSec = 0;

  for (const fullPath of wavFiles) {
    const filename = path.basename(fullPath);
    const relativePath = path.relative(datasetsRoot, fullPath).replace(/\\/g, '/');
    const parsed = parseAudioMetadataFromPath(fullPath);

    if (!parsed) {
      invalidDetails.push({
        filename: relativePath,
        error: 'Could not infer emotion label from RAVDESS/TESS/EMO-DB filename or folder.',
      });
      continue;
    }

    try {
      const buf = fs.readFileSync(fullPath);
      const decoded = decodeWavBuffer(buf);

      if (decoded.durationSec < MIN_DURATION_SEC || decoded.durationSec > MAX_DURATION_SEC) {
        invalidDetails.push({
          filename: relativePath,
          error: `Duration ${decoded.durationSec.toFixed(2)}s outside valid range (${MIN_DURATION_SEC}s–${MAX_DURATION_SEC}s).`,
        });
        continue;
      }

      const labelIndex = EMOTIONS.indexOf(parsed.emotion);
      validItems.push({
        fullPath,
        filename,
        relativePath,
        format: parsed.format,
        emotion: parsed.emotion,
        speakerId: parsed.speakerId,
        duration: Number(decoded.durationSec.toFixed(2)),
        sampleRate: decoded.sampleRate,
        valid: true,
        labelIndex,
      });

      formats[parsed.format] = (formats[parsed.format] ?? 0) + 1;
      emotionCounts[parsed.emotion]++;
      totalDurationSec += decoded.durationSec;
    } catch (err) {
      invalidDetails.push({
        filename: relativePath,
        error: err instanceof Error ? err.message : 'Corrupted WAV file',
      });
    }
  }

  const splits = splitDatasetSpeakerDisjoint(validItems);
  const classWeights = computeClassWeights(emotionCounts);
  const uniqueSpeakers = new Set(validItems.map((i) => i.speakerId)).size;

  const nonZeroCounts = Object.values(emotionCounts).filter((c) => c > 0);
  const maxC = nonZeroCounts.length ? Math.max(...nonZeroCounts) : 1;
  const minC = nonZeroCounts.length ? Math.min(...nonZeroCounts) : 1;
  const imbalanceRatio = Number((maxC / Math.max(1, minC)).toFixed(2));

  // Include up to 24 representative sample files across all emotions for interactive auditioning
  const sampleFiles: DatasetFileSummary[] = [];
  for (const emo of EMOTIONS) {
    const matches = validItems.filter((v) => v.emotion === emo).slice(0, 3);
    for (const m of matches) {
      sampleFiles.push({
        filename: m.filename,
        relativePath: m.relativePath,
        format: m.format,
        emotion: m.emotion,
        speakerId: m.speakerId,
        duration: m.duration,
        sampleRate: m.sampleRate,
        valid: true,
      });
    }
  }

  const stats: DatasetStats = {
    totalFiles: wavFiles.length,
    validFiles: validItems.length,
    invalidFiles: invalidDetails.length,
    totalDurationSec: Number(totalDurationSec.toFixed(1)),
    uniqueSpeakers,
    speakerIsolatedSplit: splits.speakerIsolated,
    splits: {
      train: splits.train.length,
      validation: splits.validation.length,
      test: splits.test.length,
    },
    formats,
    emotionDistribution: EMOTIONS.map((emotion, idx) => ({
      emotion,
      count: emotionCounts[emotion],
      classWeight: classWeights[idx],
    })),
    imbalanceRatio,
    invalidDetails: invalidDetails.slice(0, 20),
    sampleFiles,
    lastScannedAt: new Date().toISOString(),
  };

  return { items: validItems, splits, classWeights, stats };
}

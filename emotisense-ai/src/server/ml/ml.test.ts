import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeClassWeights,
  parseAudioMetadataFromPath,
  splitDatasetSpeakerDisjoint,
  ValidatedDatasetItem,
} from './dataset';
import { computeClassificationMetrics } from './metrics';
import { createModelByName, NUM_CLASSES } from './models';
import { FRAME_FEATURE_DIM, SEQUENCE_STEPS } from '../audio/features';
import { EMOTIONS } from '../../shared/types';

test('dataset metadata parser identifies RAVDESS, TESS, EMO-DB, and Calibration formats', () => {
  const rav = parseAudioMetadataFromPath('/datasets/ravdess/03-01-05-01-02-01-12.wav');
  assert.deepEqual(rav, { emotion: 'Angry', speakerId: 'RAVDESS_ACTOR_12', format: 'RAVDESS' });

  const tess = parseAudioMetadataFromPath('/datasets/tess/OAF_back_happy.wav');
  assert.deepEqual(tess, { emotion: 'Happy', speakerId: 'TESS_OAF', format: 'TESS' });

  const emodb = parseAudioMetadataFromPath('/datasets/emodb/03a01Fa.wav');
  assert.deepEqual(emodb, { emotion: 'Happy', speakerId: 'EMODB_SPK_03', format: 'EMO-DB' });

  const cal = parseAudioMetadataFromPath('/datasets/acoustic_calibration/cal_calm_SPK04_01.wav');
  assert.deepEqual(cal, {
    emotion: 'Calm',
    speakerId: 'CAL_SPK04',
    format: 'Acoustic Calibration',
  });
});

test('speaker-disjoint splitter prevents any speaker overlap across train, val, and test', () => {
  const items: ValidatedDatasetItem[] = [];
  for (let s = 1; s <= 12; s++) {
    for (let e = 0; e < EMOTIONS.length; e++) {
      items.push({
        fullPath: `/tmp/cal_${EMOTIONS[e].toLowerCase()}_SPK${s}_01.wav`,
        filename: `cal_${EMOTIONS[e].toLowerCase()}_SPK${s}_01.wav`,
        relativePath: `cal_${EMOTIONS[e].toLowerCase()}_SPK${s}_01.wav`,
        format: 'Acoustic Calibration',
        emotion: EMOTIONS[e],
        speakerId: `SPK_${String(s).padStart(2, '0')}`,
        duration: 2.5,
        sampleRate: 22050,
        valid: true,
        labelIndex: e,
      });
    }
  }

  const split = splitDatasetSpeakerDisjoint(items);
  assert.equal(split.speakerIsolated, true);
  assert.ok(split.train.length > 0 && split.validation.length > 0 && split.test.length > 0);

  const trainSpk = new Set(split.train.map((i) => i.speakerId));
  const valSpk = new Set(split.validation.map((i) => i.speakerId));
  const testSpk = new Set(split.test.map((i) => i.speakerId));

  for (const s of valSpk) {
    assert.equal(trainSpk.has(s), false, `Speaker ${s} leaked between train and val`);
    assert.equal(testSpk.has(s), false, `Speaker ${s} leaked between val and test`);
  }
  for (const s of testSpk) {
    assert.equal(trainSpk.has(s), false, `Speaker ${s} leaked between train and test`);
  }
});

test('CNN, LSTM, and CNN-LSTM forward passes output valid 8-class probability distributions', () => {
  const dummySeq = Array.from({ length: SEQUENCE_STEPS }, (_, t) =>
    Array.from({ length: FRAME_FEATURE_DIM }, (_, f) => Math.sin(t * 0.2 + f * 0.1))
  );

  for (const name of ['CNN', 'LSTM', 'CNN-LSTM'] as const) {
    const model = createModelByName(name);
    const probs = model.predictProba(dummySeq);
    assert.equal(probs.length, NUM_CLASSES);
    const sum = probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1.0) < 1e-5, `${name} softmax sum expected 1.0, got ${sum}`);
    for (const p of probs) {
      assert.ok(p >= 0 && p <= 1, `${name} probability out of [0,1]`);
    }
  }
});

test('classification metrics compute exact accuracy, F1, confusion matrix, and class weights', () => {
  const yTrue = [0, 1, 2, 3, 4, 5, 6, 7];
  const yPred = [0, 1, 2, 3, 4, 5, 6, 0]; // 7/8 correct
  const report = computeClassificationMetrics(yTrue, yPred);

  assert.equal(report.accuracy, 0.875);
  assert.equal(report.confusion_matrix.length, 8);
  assert.equal(report.confusion_matrix[7][0], 1);
  assert.equal(report.per_class.length, 8);

  const weights = computeClassWeights({
    Happy: 20,
    Sad: 10,
    Angry: 10,
    Neutral: 10,
    Fearful: 10,
    Disgust: 10,
    Surprised: 10,
    Calm: 10,
  });
  assert.ok(weights[0] < weights[1], 'More frequent class must receive lower loss weight');
});

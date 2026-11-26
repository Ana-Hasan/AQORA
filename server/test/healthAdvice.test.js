import assert from 'node:assert/strict';
import test from 'node:test';
import { buildHealthAdvice, healthAdviceRules } from '../src/healthAdvice.js';

test('all six buckets return complete, deterministic guidance within configured thresholds', () => {
  for (const rule of healthAdviceRules.thresholds) {
    const first = buildHealthAdvice(rule.bucket);
    const second = buildHealthAdvice(rule.bucket);
    assert.deepEqual(first, second);
    assert.deepEqual(first.aqi_threshold, { min: rule.min_aqi, max: rule.max_aqi });
    for (const field of ['outdoor_exercise', 'windows', 'mask_use', 'sensitive_groups', 'indoor_air_tips', 'disclaimer']) {
      assert.equal(typeof first[field], 'string', `${rule.bucket} ${field} must be a string`);
      assert.ok(first[field].trim().length > 0, `${rule.bucket} ${field} must not be empty`);
    }
    assert.match(first.disclaimer, /general guidance, not medical advice/i);
    assert.equal(Object.hasOwn(first, 'best_time_to_go_outside'), false);
  }
});

test('a lower-AQI hourly reading enables a best-time hint based only on supplied data', () => {
  const advice = buildHealthAdvice('Moderate', {
    hourlyData: [{ time: '08:00', aqi: 132 }, { time: '09:00', aqi: 108 }, { time: '10:00', aqi: 125 }],
  });
  assert.match(advice.best_time_to_go_outside, /09:00 \(AQI 108\)/);
});

test('invalid or absent hourly data does not produce a best-time hint', () => {
  for (const hourlyData of [undefined, [], [{ time: 'morning', aqi: null }]]) {
    const advice = buildHealthAdvice('Good', { hourlyData });
    assert.equal(Object.hasOwn(advice, 'best_time_to_go_outside'), false);
  }
});

test('unknown AQI buckets are rejected', () => {
  assert.throws(() => buildHealthAdvice('Unknown'), { name: 'RangeError' });
});

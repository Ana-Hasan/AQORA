import { readFileSync } from 'node:fs';

const rules = JSON.parse(readFileSync(new URL('./config/health-advice-rules.json', import.meta.url), 'utf8'));
const rulesByBucket = new Map(rules.thresholds.map((rule) => [rule.bucket, rule]));

function bestTimeFromHourlyData(hourlyData) {
  if (!Array.isArray(hourlyData) || hourlyData.length === 0) return undefined;
  const validRows = hourlyData.filter((row) => (
    row && typeof row.time === 'string' && row.aqi !== null && row.aqi !== undefined
    && row.aqi !== '' && Number.isFinite(Number(row.aqi))
  ));
  if (validRows.length === 0) return undefined;
  const best = validRows.reduce((lowest, row) => Number(row.aqi) < Number(lowest.aqi) ? row : lowest);
  return `Among the supplied hourly readings, air quality is lowest at ${best.time} (AQI ${Number(best.aqi)}); recheck current conditions before going out.`;
}

export function buildHealthAdvice(bucket, { hourlyData } = {}) {
  const rule = rulesByBucket.get(bucket);
  if (!rule) throw new RangeError(`Unsupported AQI bucket '${bucket}'.`);

  const advice = {
    rule_version: rules.version,
    bucket: rule.bucket,
    aqi_threshold: { min: rule.min_aqi, max: rule.max_aqi },
    outdoor_exercise: rule.outdoor_exercise,
    windows: rule.windows,
    mask_use: rule.mask_use,
    sensitive_groups: rule.sensitive_groups,
    indoor_air_tips: rule.indoor_air_tips,
    disclaimer: rules.disclaimer,
    sources: rules.sources,
  };
  const bestTime = bestTimeFromHourlyData(hourlyData);
  if (bestTime) advice.best_time_to_go_outside = bestTime;
  return advice;
}

export { rules as healthAdviceRules };

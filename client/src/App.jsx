import { useEffect, useState } from 'react';
import './dashboard.css';

/* eslint no-unused-vars: ["error", { "varsIgnorePattern": "^[A-Z]" }] */

const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:3001';
const PAGES = [
  { id: 'forecast', label: 'Forecast', number: '01' },
  { id: 'trends', label: 'Trends', number: '02' },
  { id: 'history', label: 'Forecast vs actual', number: '03' },
  { id: 'insights', label: 'Model Insights', number: '04' },
];
const BUCKET_COLORS = {
  Good: '#42a67a',
  Satisfactory: '#9caf45',
  Moderate: '#d6a23a',
  Poor: '#d87842',
  'Very Poor': '#ca5654',
  Severe: '#8b4866',
};
const AQI_BUCKETS = Object.keys(BUCKET_COLORS);
const CSV_HINT = 'City,Date,AQI,AQI_Bucket,PM2.5,PM10,NO2,SO2,CO,O3\nDelhi,2020-01-01,120,Moderate,45,90,21,8,0.8,28';

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || payload.error?.details?.detail || payload.error?.message || `Request failed (${response.status}).`);
  }
  return payload;
}

function formatDate(value) {
  if (!value) return '—';
  return new Intl.DateTimeFormat('en-IN', { day: '2-digit', month: 'short', year: 'numeric', timeZone: 'UTC' }).format(new Date(`${String(value).slice(0, 10)}T00:00:00Z`));
}

function useServiceStatuses() {
  const [statuses, setStatuses] = useState([
    { label: 'API', url: `${API_URL}/health`, state: 'checking' },
    { label: 'ML', url: `${API_URL}/api/ml-health`, state: 'checking' },
  ]);
  useEffect(() => {
    let active = true;
    const check = async () => {
      const result = await Promise.all(statuses.map(async (service) => {
        try {
          const body = await fetchJson(service.url);
          const healthy = service.label === 'ML'
            ? body.status === 'ok' && body.models === 'ready'
            : body.status === 'ok';
          return { ...service, state: healthy ? 'healthy' : 'unavailable' };
        } catch {
          return { ...service, state: 'unavailable' };
        }
      }));
      if (active) setStatuses(result);
    };
    check();
    const timer = window.setInterval(check, 15000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);
  return statuses;
}

function LoadingState({ label = 'Loading data…' }) {
  return <div className="state-card loading-state" role="status"><span className="loader" /><span>{label}</span></div>;
}

function ErrorState({ message, onRetry }) {
  return <div className="state-card error-state" role="alert"><div><strong>We couldn’t load this view.</strong><p>{message}</p></div>{onRetry && <button className="text-button" type="button" onClick={onRetry}>Try again ↗</button>}</div>;
}

function EmptyState({ title, children }) {
  return <div className="state-card empty-state"><span className="empty-mark" aria-hidden="true">◌</span><strong>{title}</strong><p>{children}</p></div>;
}

function CitySelect({ cities, city, onChange }) {
  return (
    <label className="city-select-label">City
      <select value={city} onChange={(event) => onChange(event.target.value)} disabled={!cities.length}>
        {cities.map((name) => <option key={name} value={name}>{name}</option>)}
      </select>
    </label>
  );
}

function ForecastInput({ source, city, setCity, cities, config, replayDate, setReplayDate, csvText, setCsvText, onSubmit, loading }) {
  const handleFile = async (event) => {
    const file = event.target.files?.[0];
    if (file) setCsvText(await file.text());
  };
  return (
    <section className="input-card">
      <div className="card-kicker"><span>FORECAST INPUT</span><span className="source-tag">{source || 'connecting'}</span></div>
      <CitySelect cities={cities} city={city} onChange={setCity} />
      {source === 'replay' ? (
        <label className="form-field">Forecast origin date
          <input type="date" value={replayDate} min={config?.replay_start_date || ''} max={config?.replay_end_date || ''} onChange={(event) => setReplayDate(event.target.value)} />
          <small>The selected day is the last observation. AQORA forecasts the next day.</small>
        </label>
      ) : source === 'manual' ? (
        <div className="form-field csv-field"><span>Recent readings CSV</span>
          <small>15 consecutive rows: 14 prior days plus the current forecast origin. Required: Date, AQI, PM2.5, PM10, NO2, SO2, CO, O3. City is optional if selected above.</small>
          <input className="file-picker" type="file" accept=".csv,text/csv" onChange={handleFile} aria-label="Upload readings CSV" />
          <textarea rows="7" value={csvText} onChange={(event) => setCsvText(event.target.value)} placeholder={CSV_HINT} spellCheck="false" aria-label="Paste readings CSV" />
        </div>
      ) : <p className="input-note">The ML adapter is connecting or unavailable.</p>}
      {source === 'manual' && <button className="primary-button" type="button" onClick={onSubmit} disabled={loading || !city || !csvText.trim()}>{loading ? 'Forecasting…' : 'Forecast tomorrow'} <span>↗</span></button>}
      {source === 'replay' && <p className="input-note replay-note">Replay uses the held-out dataset and sends only readings through the selected date.</p>}
    </section>
  );
}

function AqiGauge({ value, bucket }) {
  const color = BUCKET_COLORS[bucket] || '#5c8ca8';
  const fill = Math.max(0, Math.min(100, (Number(value) / 500) * 100));
  return (
    <div className="gauge-wrap">
      <div className="aqi-gauge" role="meter" aria-label={`Predicted AQI ${Math.round(value)}; ${bucket}`} aria-valuemin="0" aria-valuemax="500" aria-valuenow={Math.max(0, Math.min(500, Number(value)))} style={{ '--gauge-color': color, '--gauge-fill': `${fill}%` }}>
        <div className="gauge-center"><strong>{Math.round(value)}</strong><span>AQI</span></div>
      </div>
      <span className="bucket-label" style={{ '--bucket-color': color }}>{bucket}</span>
      <span className="gauge-caption">Tomorrow’s predicted air quality</span>
    </div>
  );
}

function ProbabilityBars({ probabilities }) {
  return (
    <div className="probability-list">
      {AQI_BUCKETS.filter((label) => probabilities?.[label] !== undefined).map((label) => {
        const probability = probabilities[label];
        return <div className="probability-row" key={label}>
          <span>{label}</span>
          <span className="probability-track" aria-hidden="true"><i style={{ width: `${Math.max(0, Math.min(100, probability * 100))}%`, background: BUCKET_COLORS[label] }} /></span>
          <b>{(probability * 100).toFixed(1)}%</b>
        </div>;
      })}
    </div>
  );
}

function FeatureContributions({ features, note }) {
  if (!features?.length) return <p className="muted-copy">Feature explanations are unavailable for this model.</p>;
  const maxContribution = Math.max(1, ...features.map((feature) => Math.abs(feature.contribution || 0)));
  return <>
    <div className="contribution-list">
      {features.map((item) => {
        const local = Number.isFinite(item.contribution) ? item.contribution : null;
        const width = local === null ? Math.min(100, item.importance * 100) : Math.max(4, Math.abs(local) / maxContribution * 100);
        return <div className="contribution-row" key={item.feature}>
          <div className="contribution-top"><span>{item.feature.replaceAll('_', ' ')}</span><b>{local === null ? `${(item.importance * 100).toFixed(1)}% importance` : `${local > 0 ? '+' : ''}${local.toFixed(1)} AQI`}</b></div>
          <div className="contribution-track" aria-hidden="true"><i className={local === null ? 'neutral-contribution' : local >= 0 ? 'positive-contribution' : 'negative-contribution'} style={{ width: `${width}%` }} /></div>
          <small>Observed feature value: {item.value == null ? 'missing; model imputed it' : Number(item.value).toPrecision(4)}</small>
        </div>;
      })}
    </div>
    <p className="chart-note">{note}</p>
  </>;
}

function HealthAdvice({ advice }) {
  if (!advice) return null;
  const rows = [
    ['Outdoor exercise', advice.outdoor_exercise],
    ['Windows', advice.windows],
    ['Mask use', advice.mask_use],
    ['Sensitive groups', advice.sensitive_groups],
    ['Indoor air tips', advice.indoor_air_tips],
  ];
  return <section className="advice-card">
    <div className="section-card-heading"><div><span className="card-kicker-text">AQI-BASED SUGGESTIONS</span><h2>Daily health planner</h2></div><span className="rule-version">RULES {advice.rule_version}</span></div>
    {advice.best_time_to_go_outside && <p className="best-time-hint">{advice.best_time_to_go_outside}</p>}
    <div className="advice-grid">{rows.map(([label, text]) => <article key={label}><strong>{label}</strong><p>{text}</p></article>)}</div>
    <div className="advice-footer"><strong>{advice.disclaimer}</strong><span>{advice.sources?.map((source) => <a href={source.url} key={source.url} target="_blank" rel="noreferrer">{source.name}</a>)}</span></div>
  </section>;
}

function ForecastResult({ prediction }) {
  return <div className="forecast-results">
    <section className="forecast-overview">
      <div className="gauge-panel"><div className="forecast-date-line"><span>{prediction.city}</span><span>{formatDate(prediction.prediction_date)}</span></div><AqiGauge value={prediction.aqi_prediction} bucket={prediction.aqi_bucket} />
        <div className="interval-card"><span>Prediction interval</span><strong>{Math.round(prediction.prediction_interval.lower)}–{Math.round(prediction.prediction_interval.upper)} AQI</strong><small>80% calibrated interval · ±{Math.round(prediction.prediction_interval.radius_aqi)} AQI</small></div>
      </div>
      <div className="forecast-detail-stack">
        <section className="sub-card"><div className="section-card-heading compact"><div><span className="card-kicker-text">CLASSIFICATION</span><h2>Bucket probabilities</h2></div></div><ProbabilityBars probabilities={prediction.class_probabilities} /></section>
        <section className="sub-card"><div className="section-card-heading compact"><div><span className="card-kicker-text">MODEL EXPLANATION</span><h2>Why this prediction</h2></div></div><FeatureContributions features={prediction.top_features} note={prediction.feature_importance_note} /></section>
      </div>
    </section>
    <HealthAdvice advice={prediction.health_advice} />
    <div className="forecast-meta"><span>Forecast origin: {formatDate(prediction.forecast_origin_date)}</span><span>{prediction.data_source} source</span><span>Model {prediction.model_version}</span><span>Cache {prediction.cache || '—'}</span></div>
  </div>;
}

function LineChart({ observations, prediction, title = 'Daily AQI', runningError = false }) {
  const actual = observations.map((row) => ({ date: row.Date?.slice(0, 10), value: Number(row.AQI), type: 'observed' })).filter((item) => item.date && Number.isFinite(item.value));
  const forecastPoint = prediction ? { date: prediction.prediction_date, value: Number(runningError ? prediction.running_mae : prediction.aqi_prediction), type: 'forecast' } : null;
  const points = [...actual, ...(forecastPoint ? [forecastPoint] : [])];
  if (points.length < 1) return <EmptyState title="No chart data yet">Readings will appear when the selected city has data.</EmptyState>;
  const width = 760;
  const height = 290;
  const pad = { top: 22, right: 24, bottom: 46, left: 52 };
  const values = points.map((item) => item.value);
  const minValue = Math.min(0, ...values);
  const maxValue = Math.max(100, ...values) * 1.08;
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const coords = points.map((item, index) => ({
    ...item,
    x: pad.left + (points.length === 1 ? plotWidth / 2 : (index / (points.length - 1)) * plotWidth),
    y: pad.top + plotHeight - ((item.value - minValue) / (maxValue - minValue || 1)) * plotHeight,
  }));
  const observed = coords.filter((item) => item.type === 'observed');
  const path = observed.map((point, index) => `${index === 0 ? 'M' : 'L'} ${point.x.toFixed(1)} ${point.y.toFixed(1)}`).join(' ');
  const yTicks = [0, 0.5, 1].map((fraction) => ({ value: Math.round(minValue + (maxValue - minValue) * fraction), y: pad.top + plotHeight - fraction * plotHeight }));
  const labelPoints = [coords[0], coords[Math.floor((coords.length - 1) / 2)], coords.at(-1)].filter((point, index, list) => list.findIndex((item) => item.x === point.x) === index);
  return <div className="chart-wrap">
    <div className="chart-legend"><span><i className="legend-observed" />Observed AQI</span>{forecastPoint && <span><i className="legend-prediction" />Tomorrow forecast</span>}</div>
    <svg className="data-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${title} chart. Observed points and next-day forecast are also listed in the data table below.`}>
      <title>{title}</title><desc>Daily AQI history with an optional forecast appended as a separate marked point.</desc>
      {yTicks.map((tick) => <g key={tick.value}><line x1={pad.left} x2={width - pad.right} y1={tick.y} y2={tick.y} className="grid-line" /><text x={pad.left - 10} y={tick.y + 4} textAnchor="end" className="axis-text">{tick.value}</text></g>)}
      {observed.length > 1 && <path d={path} className="observed-line" />}
      {observed.map((point) => <circle key={`${point.date}-${point.value}`} cx={point.x} cy={point.y} r="3.1" className="observed-point"><title>{formatDate(point.date)} observed: {point.value.toFixed(1)}</title></circle>)}
      {forecastPoint && (
        <>
          <line x1={observed.at(-1)?.x ?? coords.at(-1).x} y1={observed.at(-1)?.y ?? coords.at(-1).y} x2={coords.at(-1).x} y2={coords.at(-1).y} className="forecast-line" />
          <path
            d={`M ${coords.at(-1).x} ${coords.at(-1).y - 6} L ${coords.at(-1).x + 6} ${coords.at(-1).y} L ${coords.at(-1).x} ${coords.at(-1).y + 6} L ${coords.at(-1).x - 6} ${coords.at(-1).y} Z`}
            className="forecast-point"
          >
            <title>{formatDate(forecastPoint.date)} forecast: {forecastPoint.value.toFixed(1)}</title>
          </path>
        </>
      )}
      {labelPoints.map((point) => <text key={point.date} x={point.x} y={height - 14} textAnchor="middle" className="axis-text">{formatDate(point.date)}</text>)}
      <text x="15" y={height / 2} transform={`rotate(-90 15 ${height / 2})`} textAnchor="middle" className="axis-title">{runningError ? 'Running MAE (AQI)' : 'AQI'}</text>
    </svg>
    <details className="data-table-details"><summary>View chart data</summary><div className="table-scroll"><table><thead><tr><th scope="col">Date</th><th scope="col">Type</th><th scope="col">AQI</th></tr></thead><tbody>
      {points.map((point, index) => <tr key={`${point.date}-${point.type}-${index}`}><td>{formatDate(point.date)}</td><td>{point.type === 'forecast' ? 'Next-day prediction' : 'Observed'}</td><td>{point.value.toFixed(1)}</td></tr>)}
    </tbody></table></div></details>
  </div>;
}

function BarChart({ data, labelKey, valueKey, title, emptyText = 'No values available.' }) {
  const rows = data.filter((item) => Number.isFinite(Number(item[valueKey])) && item[valueKey] !== null);
  if (!rows.length) return <EmptyState title="No chart data yet">{emptyText}</EmptyState>;
  const max = Math.max(...rows.map((item) => Number(item[valueKey])), 1);
  return <div className="bar-chart" role="img" aria-label={`${title}: ${rows.map((item) => `${item[labelKey]} ${Number(item[valueKey]).toFixed(1)}`).join(', ')}`}>
    <ul>{rows.map((item) => <li key={item[labelKey]}><span>{item[labelKey]}</span><span className="bar-track" aria-hidden="true"><i style={{ width: `${Math.max(2, Number(item[valueKey]) / max * 100)}%` }} /></span><b>{Number(item[valueKey]).toFixed(1)}</b></li>)}</ul>
    <div className="bar-chart-accessible">{title}: {rows.map((item) => `${item[labelKey]} ${Number(item[valueKey]).toFixed(1)}`).join('; ')}.</div>
  </div>;
}

function TrendsPage({ city, cities, setCity, days, setDays, data, loading, error, retry, prediction }) {
  return <>
    <PageHeading eyebrow="CITY AIR PATTERNS" title="Trends" description={`Observed AQI and pollutant patterns for ${city || 'your selected city'}. The forecast point is appended only after its origin date.`} />
    <div className="view-controls"><CitySelect cities={cities} city={city} onChange={setCity} /><div className="range-switch" role="group" aria-label="AQI history range">{[7, 30, 90].map((value) => <button type="button" key={value} className={days === value ? 'selected' : ''} aria-pressed={days === value} onClick={() => setDays(value)}>{value} days</button>)}</div></div>
    {loading ? <LoadingState label="Loading city trends…" /> : error ? <ErrorState message={error} onRetry={retry} /> : !data ? <EmptyState title="Choose a city">Select a city to view air-quality trends.</EmptyState> : <div className="trend-layout">
      <section className="sub-card trend-main-card"><div className="section-card-heading"><div><span className="card-kicker-text">{days}-DAY VIEW</span><h2>AQI history</h2></div><span className="chart-range">Through {formatDate(data.end_date)}</span></div><LineChart observations={data.observations} prediction={prediction?.city === city ? prediction : null} /></section>
      <section className="sub-card"><div className="section-card-heading"><div><span className="card-kicker-text">MONTHLY PATTERN</span><h2>Seasonality</h2></div></div><BarChart data={data.monthly_seasonality} labelKey="label" valueKey="mean_aqi" title="Mean AQI by calendar month" emptyText="No AQI values in the trailing year." /><p className="chart-note">Monthly means are calculated from available readings in the year ending on the selected forecast origin.</p></section>
      <section className="sub-card"><div className="section-card-heading"><div><span className="card-kicker-text">MOST RECENT AVAILABLE</span><h2>Pollutant breakdown</h2></div></div><BarChart data={data.pollutant_breakdown} labelKey="name" valueKey="value" title="Latest available concentration by pollutant" emptyText="Pollutant readings are unavailable." /><p className="chart-note">Values retain the measurement units in the source dataset. Dates may differ when a pollutant was missing on the latest day.</p></section>
    </div>}
  </>;
}

function PageHeading({ eyebrow, title, description }) {
  return <div className="page-heading"><span className="card-kicker-text">{eyebrow}</span><h1>{title}</h1><p>{description}</p></div>;
}

function ForecastPage({ cities, city, setCity, source, config, replayDate, setReplayDate, csvText, setCsvText, prediction, loading, error, onSubmit, retry, lastUpdated }) {
  return <>
    <PageHeading eyebrow="NEXT-DAY AQI OUTLOOK" title="Forecast for tomorrow" description="A city-level forecast, its supporting signals, and practical guidance for planning your day." />
    <ForecastInput source={source} city={city} setCity={setCity} cities={cities} config={config} replayDate={replayDate} setReplayDate={setReplayDate} csvText={csvText} setCsvText={setCsvText} onSubmit={onSubmit} loading={loading} />
    {loading ? <LoadingState label="Preparing tomorrow’s forecast…" /> : error ? <ErrorState message={error} onRetry={retry} /> : prediction ? <ForecastResult prediction={prediction} /> : <EmptyState title="Ready when your readings are">Select a city and {source === 'replay' ? 'choose a replay date' : 'paste or upload recent readings'} to see tomorrow’s AQI and advice.</EmptyState>}
    {lastUpdated && <p className="updated-at">Latest forecast loaded {lastUpdated}.</p>}
  </>;
}

function ForecastHistoryPage({ city, cities, setCity, forecasts, loading, error, days, setDays, retry }) {
  const chronological = [...forecasts].reverse();
  let absoluteTotal = 0;
  let signedTotal = 0;
  let count = 0;
  const rows = chronological.map((item) => {
    const actual = item.actual?.aqi;
    if (Number.isFinite(actual)) {
      const errorValue = item.aqi_prediction - actual;
      absoluteTotal += Math.abs(errorValue);
      signedTotal += errorValue;
      count += 1;
      return { ...item, actualError: errorValue, runningMae: absoluteTotal / count, runningBias: signedTotal / count };
    }
    return { ...item, actualError: null, runningMae: count ? absoluteTotal / count : null, runningBias: count ? signedTotal / count : null };
  });
  const completed = rows.filter((item) => Number.isFinite(item.actual?.aqi));
  const latest = completed.at(-1);
  const runningSeries = completed.map((item) => ({ Date: item.prediction_date, AQI: item.runningMae }));
  return <>
    <PageHeading eyebrow="PERSISTED FORECASTS" title="Forecast vs actual" description="Compare stored predictions with the observed AQI when matching readings are available." />
    <div className="view-controls"><CitySelect cities={cities} city={city} onChange={setCity} /><label className="city-select-label">Recent forecasts<select value={days} onChange={(event) => setDays(Number(event.target.value))}><option value="30">30 forecasts</option><option value="90">90 forecasts</option><option value="365">365 forecasts</option></select></label></div>
    {loading ? <LoadingState label="Loading saved forecasts…" /> : error ? <ErrorState message={error} onRetry={retry} /> : forecasts.length === 0 ? <EmptyState title="No saved forecasts yet">Forecasts created for {city || 'this city'} will appear here and be matched to actual readings when available.</EmptyState> : <>
      <div className="metric-row"><MetricCard label="Forecasts stored" value={String(forecasts.length)} detail={`For ${city}`} /><MetricCard label="Actuals matched" value={String(completed.length)} detail="Target-day AQI readings found" /><MetricCard label="Running MAE" value={latest ? `${latest.runningMae.toFixed(1)} AQI` : '—'} detail={latest ? `Mean signed error ${latest.runningBias > 0 ? '+' : ''}${latest.runningBias.toFixed(1)} AQI` : 'Waiting for matching actuals'} /></div>
      <div className={`history-panels ${completed.length > 0 ? 'with-error-chart' : 'table-only'}`}>
        {completed.length > 0 && <section className="sub-card history-error-panel"><div className="section-card-heading"><div><span className="card-kicker-text">ERROR OVER TIME</span><h2>Running mean absolute error</h2></div></div><LineChart observations={runningSeries} title="Running mean absolute AQI error" runningError /></section>}
        <section className="sub-card history-table-card"><div className="section-card-heading"><div><span className="card-kicker-text">SAVED PREDICTIONS</span><h2>What was forecast</h2></div><span className="chart-range">Newest first</span></div>
          <div className="table-scroll"><table><thead><tr><th scope="col">Target date</th><th scope="col">Forecast</th><th scope="col">Bucket</th><th scope="col">Actual AQI</th><th scope="col">Error</th><th scope="col">Interval</th></tr></thead><tbody>{[...rows].reverse().map((item) => <tr key={item.id}><td>{formatDate(item.prediction_date)}</td><td>{Math.round(item.aqi_prediction)}</td><td><BucketText bucket={item.aqi_bucket} /></td><td>{Number.isFinite(item.actual?.aqi) ? Math.round(item.actual.aqi) : 'Pending'}</td><td>{Number.isFinite(item.actualError) ? `${item.actualError > 0 ? '+' : ''}${item.actualError.toFixed(1)}` : '—'}</td><td>{Math.round(item.prediction_interval.lower)}–{Math.round(item.prediction_interval.upper)}</td></tr>)}</tbody></table></div>
        </section>
      </div>
    </>}
  </>;
}

function BucketText({ bucket }) {
  return <span className="bucket-text" style={{ '--bucket-color': BUCKET_COLORS[bucket] || '#587a90' }}><i aria-hidden="true" />{bucket}</span>;
}

function MetricCard({ label, value, detail }) {
  return <article className="metric-card"><span>{label}</span><strong>{value}</strong><small>{detail}</small></article>;
}

function reportNumber(value) {
  if (value === null || value === undefined) return '—';
  return typeof value === 'number' ? String(value) : String(value);
}

function ReportFigure({ path, title, alt }) {
  const [failed, setFailed] = useState(false);
  const source = `${API_URL}/api/reports/${path}`;
  return <figure className="insight-figure">
    {failed
      ? <div className="report-missing" role="status">Saved figure unavailable: <code>{path}</code></div>
      : <a href={source} target="_blank" rel="noreferrer"><img src={source} alt={alt} loading="lazy" onError={() => setFailed(true)} /></a>}
    <figcaption>{title}</figcaption>
  </figure>;
}

function InsightSection({ eyebrow, title, children, className = '' }) {
  return <section className={`insight-section ${className}`}><div className="insight-section-heading"><span className="card-kicker-text">{eyebrow}</span><h2>{title}</h2></div>{children}</section>;
}

function ComparisonTable({ report, task }) {
  const metrics = task === 'regression'
    ? ['MAE', 'RMSE', 'R2', 'MAPE_percent']
    : ['accuracy', 'macro_F1', 'weighted_F1', 'accuracy_within_one_bucket', 'quadratic_weighted_kappa'];
  const baselineBlock = task === 'regression' ? 'regression' : 'classification';
  const validationBlock = report.baselines?.validation || {};
  const testBlock = report.baselines?.test || {};
  const baselineValidation = validationBlock[baselineBlock] || validationBlock;
  const baselineTest = testBlock[baselineBlock] || testBlock;
  const rows = [
    ...Object.entries(baselineValidation).map(([name, validationMetrics]) => ({
      name: `${name} · baseline`, validationMetrics, testMetrics: baselineTest[name], baseline: true,
    })),
    ...Object.entries(report.models || {}).map(([name, model]) => ({
      name, validationMetrics: model.validation_metrics, testMetrics: model.test_metrics,
      winner: name === report.winner,
    })),
  ];
  return <div className="table-scroll insights-table-wrap"><table className="insights-table">
    <thead><tr><th scope="col">Model</th>{metrics.map((metric) => <th scope="col" key={`val-${metric}`}>Validation {metric}</th>)}{metrics.map((metric) => <th scope="col" key={`test-${metric}`}>Test {metric}</th>)}</tr></thead>
    <tbody>{rows.map((row) => <tr key={row.name} className={`${row.winner ? 'winner-row' : ''} ${row.baseline ? 'baseline-row' : ''}`}>
      <th scope="row">{row.name}{row.winner && <span className="winner-tag">Winner</span>}</th>
      {metrics.map((metric) => <td key={`val-${metric}`}>{reportNumber(row.validationMetrics?.[metric])}</td>)}
      {metrics.map((metric) => <td key={`test-${metric}`}>{reportNumber(row.testMetrics?.[metric])}</td>)}
    </tr>)}</tbody>
  </table></div>;
}

function ConfusionTable({ metrics }) {
  if (!metrics?.confusion_matrix?.length || !metrics.confusion_matrix_labels?.length) return <p className="source-note">No confusion matrix is recorded in this report.</p>;
  const labels = metrics.confusion_matrix_labels;
  return <div className="table-scroll"><table className="confusion-table"><caption>Saved test confusion matrix · rows are actual buckets, columns are predicted buckets</caption>
    <thead><tr><th scope="col">Actual ↓ / Predicted →</th>{labels.map((label) => <th scope="col" key={label}>{label}</th>)}</tr></thead>
    <tbody>{metrics.confusion_matrix.map((row, index) => <tr key={labels[index]}><th scope="row">{labels[index]}</th>{row.map((count, column) => <td key={`${index}-${column}`}>{reportNumber(count)}</td>)}</tr>)}</tbody>
  </table></div>;
}

function SplitRanges({ splitSummary }) {
  if (!splitSummary) return <p className="source-note">Split dates and counts are not present in the saved baseline report.</p>;
  const rows = ['train', 'validation', 'test'].map((name) => [name, splitSummary[name]]);
  return <div className="table-scroll"><table className="split-table"><thead><tr><th scope="col">Split</th><th scope="col">Target date range</th><th scope="col">Rows</th></tr></thead>
    <tbody>{rows.map(([name, split]) => <tr key={name}><th scope="row">{name}</th><td>{split?.target_date_start || '—'} – {split?.target_date_end || '—'}</td><td>{reportNumber(split?.row_count)}</td></tr>)}</tbody>
  </table></div>;
}

function PerClassTable({ metrics }) {
  const entries = Object.entries(metrics?.per_class || {});
  if (!entries.length) return null;
  return <div className="table-scroll"><table><caption>Saved test precision, recall, and F1 by AQI bucket</caption><thead><tr><th scope="col">Bucket</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">Support</th></tr></thead>
    <tbody>{entries.map(([bucket, row]) => <tr key={bucket}><th scope="row">{bucket}</th><td>{reportNumber(row.precision)}</td><td>{reportNumber(row.recall)}</td><td>{reportNumber(row.f1)}</td><td>{reportNumber(row.support)}</td></tr>)}</tbody>
  </table></div>;
}

function ModelInsightsPage() {
  const [bundle, setBundle] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [reload, setReload] = useState(0);
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError('');
    Promise.all([
      fetchJson(`${API_URL}/api/model-info`),
      fetchJson(`${API_URL}/api/reports/regression/regression_report.json`),
      fetchJson(`${API_URL}/api/reports/classification/classification_report.json`),
      fetchJson(`${API_URL}/api/reports/baselines.json`),
      fetchJson(`${API_URL}/api/reports/data_summary.json`),
      fetchJson(`${API_URL}/api/reports/unsupervised/unsupervised_summary.json`),
      fetchJson(`${API_URL}/api/reports/experiments/experiments.json`),
    ]).then(([modelInfo, regression, classification, baselines, dataSummary, unsupervised, experiments]) => {
      if (active) setBundle({ modelInfo, regression, classification, baselines, dataSummary, unsupervised, experiments });
    }).catch((loadError) => { if (active) setError(loadError.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [reload]);

  if (loading) return <><PageHeading eyebrow="SAVED EVALUATION ARTIFACTS" title="Model insights" description="Training results and analysis loaded directly from the saved reports." /><LoadingState label="Loading saved model reports…" /></>;
  if (error) return <><PageHeading eyebrow="SAVED EVALUATION ARTIFACTS" title="Model insights" description="Training results and analysis loaded directly from the saved reports." /><ErrorState message={error} onRetry={() => setReload((value) => value + 1)} /></>;
  if (!bundle) return <EmptyState title="No saved reports">Run the ML training and unsupervised analysis commands to create report artifacts.</EmptyState>;

  const { modelInfo, regression, classification, baselines, dataSummary, unsupervised, experiments } = bundle;
  const splitSummary = baselines.protocol?.split_summary;
  const dateRange = unsupervised.date_range || [];
  const keptCities = dataSummary.cities_kept || [];
  const droppedCities = Object.keys(dataSummary.cities_dropped || {});
  const classMetrics = classification.winner_test_metrics;
  const aucRows = Object.entries(classification.one_vs_rest_test_auc || {});
  const clusterAssignments = unsupervised.cluster_assignments || {};

  return <>
    <PageHeading eyebrow="SAVED EVALUATION ARTIFACTS" title="Model insights" description="Training results, test diagnostics, and city analyses. Values are presented from the saved report files without recalculation." />
    <div className="insights-summary-strip">
      <div><span className="card-kicker-text">REGRESSION WINNER</span><strong>{regression.winner || modelInfo.regression?.model || 'Not recorded'}</strong><small>Validation-selected · regression report</small></div>
      <div><span className="card-kicker-text">CLASSIFICATION WINNER</span><strong>{classification.winner || modelInfo.classification?.model || 'Not recorded'}</strong><small>Validation-selected · classification report</small></div>
      <div><span className="card-kicker-text">MODEL VERSION</span><strong>{modelInfo.model_version || 'Not recorded'}</strong><small>From saved model metadata</small></div>
    </div>

    <InsightSection eyebrow="TEMPORAL EVALUATION" title="Train, validation, and test dates">
      <p className="source-note">{baselines.protocol?.split_unit || 'Split protocol not recorded.'} · {splitSummary?.date_assignment || 'Date assignment not recorded.'}</p>
      <SplitRanges splitSummary={splitSummary} />
      <p className="insight-note">{baselines.protocol?.note || regression.protocol?.test_covid_note || 'COVID shift note is not present in the saved reports.'}</p>
    </InsightSection>

    <InsightSection eyebrow="NEXT-DAY AQI REGRESSION" title="Regression comparison">
      <div className="winner-callout"><span>Validation winner</span><strong>{regression.winner}</strong><p>{regression.validation_diagnostic || 'Selection diagnostics are not present in this report.'}</p></div>
      <ComparisonTable report={regression} task="regression" />
      <div className="insight-figure-grid two-up">
        <ReportFigure path="regression/model_comparison.png" title="Saved model comparison plot" alt="Regression comparison plot saved by training run" />
        <ReportFigure path="regression/predicted_vs_actual_test.png" title="Predicted vs actual · saved test set" alt="Predicted versus actual AQI values on the held-out test set" />
        <ReportFigure path="regression/test_residual_diagnostics.png" title="Residual histogram and residuals vs predicted" alt="Saved regression residual diagnostic plots" />
        <ReportFigure path="regression/permutation_importance_validation.png" title="Permutation importance · validation data" alt="Saved regression validation permutation feature importance" />
        <ReportFigure path="regression/feature_importance_xgboost_regressor.png" title="XGBoost tree feature importance" alt="Saved XGBoost regression feature importance plot" />
        <ReportFigure path="regression/learning_curve.png" title="Regression learning curve" alt="Saved regression learning curve" />
      </div>
    </InsightSection>

    <InsightSection eyebrow="NEXT-DAY AQI BUCKET" title="Classification comparison">
      <div className="winner-callout"><span>Validation winner</span><strong>{classification.winner}</strong><p>{classification.protocol?.selection || 'Validation selection protocol is not present in this report.'}</p></div>
      <ComparisonTable report={classification} task="classification" />
      <div className="insight-figure-grid two-up">
        <ReportFigure path="classification/model_comparison.png" title="Saved model comparison plot" alt="Classification comparison plot saved by training run" />
        <ReportFigure path="classification/confusion_best_model.png" title="Best model confusion matrix · saved test set" alt="Saved classification confusion matrix for the selected model" />
        <ReportFigure path="classification/confusion_persistence_baseline.png" title="Persistence baseline confusion matrix · saved test set" alt="Saved persistence baseline classification confusion matrix" />
        <ReportFigure path="classification/roc_one_vs_rest_test.png" title="One-vs-rest ROC curves · saved test set" alt="Saved one-versus-rest ROC curves by AQI category" />
        <ReportFigure path="classification/precision_recall_one_vs_rest_test.png" title="Precision-recall curves · saved test set" alt="Saved precision recall curves by AQI category" />
        <ReportFigure path="classification/tree_feature_importance.png" title="Best tree feature importance" alt="Saved feature importance plot for the best tree classifier" />
        <ReportFigure path="classification/shap_summary_best_tree.png" title="SHAP summary · best tree model" alt="Saved SHAP summary for the best tree classifier" />
        <ReportFigure path="classification/learning_curve.png" title="Classification learning curve" alt="Saved classification learning curve" />
      </div>
      <h3 className="insight-subheading">Exact saved test confusion matrix</h3><ConfusionTable metrics={classMetrics} />
      <h3 className="insight-subheading">Per-bucket test metrics</h3><PerClassTable metrics={classMetrics} />
      {aucRows.length > 0 && <><h3 className="insight-subheading">Test ROC AUC and average precision</h3><div className="table-scroll"><table><thead><tr><th scope="col">Bucket</th><th scope="col">ROC AUC</th><th scope="col">Average precision</th><th scope="col">Support</th></tr></thead><tbody>{aucRows.map(([label, row]) => <tr key={label}><th scope="row">{label}</th><td>{reportNumber(row.roc_auc)}</td><td>{reportNumber(row.average_precision)}</td><td>{reportNumber(row.support)}</td></tr>)}</tbody></table></div></>}
    </InsightSection>

    <InsightSection eyebrow="CITY AIR PROFILES" title="Clusters and anomalies">
      <div className="insight-figure-grid two-up">
        <ReportFigure path="unsupervised/city_clusters_pca.png" title="City clusters · PCA projection" alt="Saved PCA plot of city air-quality clusters with city labels" />
        <ReportFigure path="unsupervised/anomalies_top_cities.png" title="AQI over time with Isolation Forest anomalies" alt="Saved anomaly plots showing flagged days for selected cities" />
      </div>
      <div className="cluster-description-grid">{Object.entries(clusterAssignments.clusters || {}).map(([id, description]) => <article key={id}><span>CLUSTER {id}</span><p>{description}</p></article>)}</div>
      {unsupervised.anomaly_analysis?.event_check_note && <p className="insight-note">{unsupervised.anomaly_analysis.event_check_note}</p>}
    </InsightSection>

    <InsightSection eyebrow="DATA SCOPE" title="Limitations">
      <div className="limitations-grid">
        <article><strong>Dataset period</strong><p>{dateRange.length === 2 ? `${dateRange[0]} – ${dateRange[1]}` : 'Date range not recorded in saved reports.'}</p></article>
        <article><strong>COVID period shift</strong><p>{baselines.protocol?.note || regression.protocol?.test_covid_note || 'COVID period note not recorded.'}</p></article>
        <article><strong>Weather features</strong><p>{experiments.weather?.status === 'not_run' ? experiments.weather.reason : experiments.weather?.reason || 'Weather-data experiment status is not recorded.'}</p></article>
        <article><strong>City coverage</strong><p>{reportNumber(dataSummary.cities_kept?.length)} cities retained from {reportNumber(dataSummary.input_rows)} raw rows; {reportNumber(droppedCities.length)} cities dropped.</p><small>{keptCities.map((cityRow) => cityRow.city).join(', ') || 'City list not recorded.'}{droppedCities.length ? ` · Dropped: ${droppedCities.join(', ')}` : ''}</small></article>
      </div>
      <p className="source-note">Data scope is from the saved data summary and unsupervised report; COVID and weather notes are from saved evaluation reports.</p>
    </InsightSection>
  </>;
}

export default function App() {
  const serviceStatuses = useServiceStatuses();
  const [page, setPage] = useState('forecast');
  const [config, setConfig] = useState(null);
  const [cities, setCities] = useState([]);
  const [city, setCity] = useState('');
  const [replayDate, setReplayDate] = useState('');
  const [csvText, setCsvText] = useState('');
  const [prediction, setPrediction] = useState(null);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [bootstrapLoading, setBootstrapLoading] = useState(true);
  const [bootstrapRetryKey, setBootstrapRetryKey] = useState(0);
  const [forecastError, setForecastError] = useState('');
  const [lastUpdated, setLastUpdated] = useState('');
  const [trendDays, setTrendDays] = useState(30);
  const [trendData, setTrendData] = useState(null);
  const [trendLoading, setTrendLoading] = useState(false);
  const [trendError, setTrendError] = useState('');
  const [historyDays, setHistoryDays] = useState(30);
  const [forecasts, setForecasts] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const source = config?.data_source;

  useEffect(() => {
    let active = true;
    let timer;
    let attempt = 0;
    const connect = async () => {
      try {
        const [serviceConfig, cityResponse] = await Promise.all([
          fetchJson(`${API_URL}/api/config`),
          fetchJson(`${API_URL}/api/cities`),
        ]);
        if (!active) return;
        const available = cityResponse.cities || [];
        setConfig(serviceConfig);
        setCities(available);
        setCity((selected) => selected || available[0] || '');
        setReplayDate(serviceConfig.replay_end_date || '');
        setForecastError('');
        setBootstrapLoading(false);
      } catch (error) {
        if (!active) return;
        if (attempt < 5) {
          const delay = Math.min(1000 * (2 ** attempt), 8000);
          attempt += 1;
          timer = window.setTimeout(connect, delay);
        } else {
          setForecastError(error.message);
          setBootstrapLoading(false);
        }
      }
    };
    connect();
    return () => { active = false; window.clearTimeout(timer); };
  }, [bootstrapRetryKey]);

  const loadReplayForecast = async (selectedCity = city, selectedDate = replayDate) => {
    if (!selectedCity || !selectedDate) return;
    setForecastLoading(true);
    setForecastError('');
    setPrediction(null);
    try {
      const url = new URL(`${API_URL}/api/forecast`);
      url.searchParams.set('city', selectedCity);
      url.searchParams.set('replay_date', selectedDate);
      const result = await fetchJson(url);
      setPrediction(result);
      setLastUpdated(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }));
    } catch (error) {
      setForecastError(error.message);
    } finally {
      setForecastLoading(false);
    }
  };

  useEffect(() => {
    if (source !== 'replay' || !city || !replayDate) return undefined;
    let active = true;
    setForecastLoading(true);
    setForecastError('');
    const url = new URL(`${API_URL}/api/forecast`);
    url.searchParams.set('city', city);
    url.searchParams.set('replay_date', replayDate);
    fetchJson(url).then((result) => {
      if (active) {
        setPrediction(result);
        setLastUpdated(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }));
      }
    }).catch((error) => { if (active) setForecastError(error.message); })
      .finally(() => { if (active) setForecastLoading(false); });
    return () => { active = false; };
  }, [source, city, replayDate]);

  const submitManualForecast = async () => {
    setForecastLoading(true);
    setForecastError('');
    setPrediction(null);
    try {
      const result = await fetchJson(`${API_URL}/api/forecast?city=${encodeURIComponent(city)}`, {
        method: 'POST', headers: { 'Content-Type': 'text/csv' }, body: csvText,
      });
      setPrediction(result);
      setLastUpdated(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }));
    } catch (error) { setForecastError(error.message); }
    finally { setForecastLoading(false); }
  };

  const loadTrends = async () => {
    if (!city) return;
    setTrendLoading(true);
    setTrendError('');
    try {
      const params = new URLSearchParams({ city, days: String(trendDays) });
      const origin = prediction?.city === city ? prediction.forecast_origin_date : source === 'replay' ? replayDate : undefined;
      if (origin) params.set('end_date', origin);
      setTrendData(await fetchJson(`${API_URL}/api/trends?${params}`));
    } catch (error) { setTrendError(error.message); }
    finally { setTrendLoading(false); }
  };

  useEffect(() => { if (page === 'trends' && city) loadTrends(); }, [page, city, trendDays, prediction?.prediction_date, replayDate]);

  const loadForecastHistory = async () => {
    if (!city) return;
    setHistoryLoading(true);
    setHistoryError('');
    try {
      const params = new URLSearchParams({ city, days: String(historyDays) });
      const result = await fetchJson(`${API_URL}/api/history?${params}`);
      setForecasts(result.forecasts || []);
    } catch (error) { setHistoryError(error.message); }
    finally { setHistoryLoading(false); }
  };

  useEffect(() => { if (page === 'history' && city) loadForecastHistory(); }, [page, city, historyDays]);

  const allHealthy = serviceStatuses.every((item) => item.state === 'healthy');

  return <div className="app-shell">
    <header className="topbar">
      <a className="brand" href="#forecast" aria-label="AQORA dashboard home" onClick={(event) => { event.preventDefault(); setPage('forecast'); }}><span className="brand-word">aqora</span><span className="brand-spark" aria-hidden="true" /></a>
      <nav className="dashboard-nav" aria-label="Dashboard pages">{PAGES.map((item) => <button type="button" key={item.id} className={page === item.id ? 'active' : ''} aria-current={page === item.id ? 'page' : undefined} onClick={() => setPage(item.id)}><span>{item.number}</span>{item.label}</button>)}</nav>
      <div className="service-status" aria-label="Service status">{serviceStatuses.map((item) => <span className={`status-pill ${item.state}`} key={item.label}><i className="status-dot" />{item.label}</span>)}<span className={`status-pill ${allHealthy ? 'healthy' : ''}`}>{allHealthy ? 'All ready' : 'Connecting'}</span></div>
    </header>
    <main className="dashboard">
      {page === 'forecast' && <ForecastPage cities={cities} city={city} setCity={(next) => { setCity(next); setPrediction(null); }} source={source} config={config} replayDate={replayDate} setReplayDate={setReplayDate} csvText={csvText} setCsvText={setCsvText} prediction={prediction} loading={forecastLoading || bootstrapLoading} error={forecastError} onSubmit={submitManualForecast} retry={() => { if (!config || !cities.length) { setForecastError(''); setBootstrapLoading(true); setBootstrapRetryKey((key) => key + 1); } else if (source === 'replay') { loadReplayForecast(); } else { submitManualForecast(); } }} lastUpdated={lastUpdated} />}
      {page === 'trends' && <TrendsPage city={city} cities={cities} setCity={(next) => { setCity(next); setTrendData(null); }} days={trendDays} setDays={setTrendDays} data={trendData} loading={trendLoading} error={trendError} retry={loadTrends} prediction={prediction} />}
      {page === 'history' && <ForecastHistoryPage city={city} cities={cities} setCity={(next) => { setCity(next); setForecasts([]); }} forecasts={forecasts} loading={historyLoading} error={historyError} days={historyDays} setDays={setHistoryDays} retry={loadForecastHistory} />}
      {page === 'insights' && <ModelInsightsPage />}
      <footer className="footer"><span>Forecasts are estimates for planning, not a guarantee of local conditions.</span><span>AQORA · {source?.toUpperCase() || 'ML FORECASTS'}</span></footer>
    </main>
  </div>;
}

import mongoose from 'mongoose';

const actualSchema = new mongoose.Schema({
  aqi: { type: Number, default: null },
  bucket: { type: String, default: null },
  observedAt: { type: Date, default: null },
}, { _id: false });

const predictionSchema = new mongoose.Schema({
  city: { type: String, required: true, trim: true },
  forecastOriginDate: { type: Date, required: true },
  targetDate: { type: Date, required: true },
  modelVersion: { type: String, required: true },
  inputsHash: { type: String, required: true },
  source: { type: String, required: true, enum: ['manual', 'replay', 'live'] },
  aqiPrediction: { type: Number, required: true },
  aqiBucket: { type: String, required: true },
  classProbabilities: { type: mongoose.Schema.Types.Mixed, required: true },
  predictionInterval: { type: mongoose.Schema.Types.Mixed, required: true },
  topFeatures: { type: [mongoose.Schema.Types.Mixed], default: [] },
  featureImportanceNote: { type: String, default: '' },
  actual: { type: actualSchema, default: () => ({}) },
}, { timestamps: true });

predictionSchema.index(
  { city: 1, targetDate: 1, modelVersion: 1, inputsHash: 1 },
  { unique: true, name: 'forecast_cache_key' },
);
predictionSchema.index({ city: 1, targetDate: -1 }, { name: 'city_history' });

export const Prediction = mongoose.models.Prediction || mongoose.model('Prediction', predictionSchema);

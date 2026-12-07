import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Search, Trash2 } from 'lucide-react';
import {
  clearPredictions,
  deletePrediction,
  fetchPredictions,
} from '../services/api';
import {
  EMOTION_META,
  EMOTIONS,
  MODEL_NAMES,
  PredictionRecord,
} from '../shared/types';

export const AnalyticsPage: React.FC = () => {
  const [predictions, setPredictions] = useState<PredictionRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [emotionFilter, setEmotionFilter] = useState<string>('ALL');
  const [modelFilter, setModelFilter] = useState<string>('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [confirmClear, setConfirmClear] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchPredictions({ limit: 300 });
      setPredictions(data.predictions);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load analytics.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const filtered = useMemo(() => {
    return predictions.filter((p) => {
      if (emotionFilter !== 'ALL' && p.predicted_emotion !== emotionFilter) return false;
      if (modelFilter !== 'ALL' && p.model_name !== modelFilter) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        return (
          p.filename.toLowerCase().includes(q) ||
          p.predicted_emotion.toLowerCase().includes(q) ||
          p.model_name.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [predictions, emotionFilter, modelFilter, searchQuery]);

  const distributionData = useMemo(() => {
    return EMOTIONS.map((emotion) => {
      const items = filtered.filter((p) => p.predicted_emotion === emotion);
      const avgConf =
        items.length > 0
          ? items.reduce((acc, cur) => acc + cur.confidence, 0) / items.length
          : 0;
      return {
        emotion,
        count: items.length,
        avgConfidencePct: Number((avgConf * 100).toFixed(1)),
        color: EMOTION_META[emotion].color,
      };
    });
  }, [filtered]);

  const trendData = useMemo(() => {
    const ordered = [...filtered].reverse().slice(-30);
    return ordered.map((p, idx) => ({
      run: `#${p.id}`,
      index: idx + 1,
      confidencePct: Number((p.confidence * 100).toFixed(1)),
      latencyMs: p.processing_time,
      emotion: p.predicted_emotion,
    }));
  }, [filtered]);

  const handleDeleteOne = async (id: number) => {
    try {
      await deletePrediction(id);
      setPredictions((prev) => prev.filter((p) => p.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed.');
    }
  };

  const handleClearAll = async () => {
    try {
      await clearPredictions();
      setPredictions([]);
      setConfirmClear(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to clear history.');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-display font-bold text-white">Emotion Analytics</h1>
          <p className="text-sm text-slate-400 mt-0.5">
            Explore vocal emotion distributions, confidence breakdowns, and chronological prediction trends.
          </p>
        </div>

        {predictions.length > 0 && (
          <div className="flex items-center gap-2">
            {!confirmClear ? (
              <button
                type="button"
                onClick={() => setConfirmClear(true)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-red-300 bg-red-500/10 border border-red-500/30 rounded-lg hover:bg-red-500/20 transition-colors cursor-pointer whitespace-nowrap"
              >
                <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Clear History</span>
              </button>
            ) : (
              <div className="flex items-center gap-2 bg-red-950/60 border border-red-500/40 rounded-lg px-3 py-1.5">
                <span className="text-xs text-red-200">Delete all {predictions.length} records?</span>
                <button
                  type="button"
                  onClick={handleClearAll}
                  className="px-2.5 py-1 text-xs font-semibold text-white bg-red-600 hover:bg-red-500 rounded cursor-pointer"
                >
                  Confirm
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  className="px-2 py-1 text-xs text-slate-300 hover:text-white cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {error && (
        <div role="alert" className="rounded-xl p-4 bg-red-500/10 border border-red-500/30 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Filter Bar */}
      <div className="glass-panel rounded-xl p-4 flex flex-col md:flex-row items-stretch md:items-center gap-4">
        <div className="relative flex-1">
          <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search recordings by filename, emotion, or model..."
            aria-label="Search prediction history"
            className="w-full pl-9 pr-3 py-2 text-sm bg-[#090F1D] border border-slate-800 rounded-lg text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-400">
            <span>Emotion</span>
            <select
              value={emotionFilter}
              onChange={(e) => setEmotionFilter(e.target.value)}
              className="bg-[#090F1D] border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-indigo-500"
            >
              <option value="ALL">All emotions</option>
              {EMOTIONS.map((e) => (
                <option key={e} value={e}>
                  {e}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-2 text-xs text-slate-400">
            <span>Model</span>
            <select
              value={modelFilter}
              onChange={(e) => setModelFilter(e.target.value)}
              className="bg-[#090F1D] border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-indigo-500"
            >
              <option value="ALL">All models</option>
              {MODEL_NAMES.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="glass-panel rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-display font-semibold text-white">
              Emotion Frequency Comparison
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Filtered count of predictions per vocal emotion class ({filtered.length} matching records)
            </p>
          </div>
          <div className="h-[240px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={distributionData} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="emotion" tick={{ fill: '#CBD5E1', fontSize: 11 }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                <YAxis allowDecimals={false} tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0E1525', borderColor: 'rgba(148,163,184,0.2)', borderRadius: '8px', fontSize: '12px', color: '#F1F5F9' }}
                />
                <Bar dataKey="count" name="Predictions" radius={[6, 6, 0, 0]} maxBarSize={34}>
                  {distributionData.map((d) => (
                    <Cell key={d.emotion} fill={d.color} fillOpacity={0.88} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-panel rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-display font-semibold text-white">
              Mean Softmax Confidence by Emotion
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Average top-class softmax score (%) across predictions per emotion
            </p>
          </div>
          <div className="h-[240px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={distributionData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="emotion" tick={{ fill: '#CBD5E1', fontSize: 11 }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                <Tooltip
                  formatter={(v: unknown) => [`${Number(v).toFixed(1)}%`, 'Mean Confidence']}
                  contentStyle={{ backgroundColor: '#0E1525', borderColor: 'rgba(148,163,184,0.2)', borderRadius: '8px', fontSize: '12px', color: '#F1F5F9' }}
                />
                <Bar dataKey="avgConfidencePct" name="Avg Confidence" radius={[6, 6, 0, 0]} maxBarSize={34}>
                  {distributionData.map((d) => (
                    <Cell key={d.emotion} fill={d.color} fillOpacity={0.75} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Prediction History Trend */}
      <div className="glass-panel rounded-xl p-6 space-y-4">
        <div>
          <h2 className="text-base font-display font-semibold text-white">
            Prediction Confidence Trend Over Recent Runs
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Sequential confidence trajectory across the latest 30 logged predictions
          </p>
        </div>
        {trendData.length === 0 ? (
          <p className="text-sm text-slate-400 py-8 text-center">
            Run audio analyses to populate the chronological confidence trend chart.
          </p>
        ) : (
          <div className="h-[220px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={trendData} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                <XAxis dataKey="run" tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }} axisLine={{ stroke: '#1E293B' }} tickLine={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0E1525', borderColor: 'rgba(148,163,184,0.2)', borderRadius: '8px', fontSize: '12px', color: '#F1F5F9' }}
                  formatter={(v: unknown) => [`${Number(v).toFixed(1)}%`, 'Confidence']}
                />
                <Line type="monotone" dataKey="confidencePct" stroke="#6366F1" strokeWidth={2.2} dot={{ r: 3.5, fill: '#38BDF8' }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Full History Table */}
      <div className="glass-panel rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-800/80 flex items-center justify-between">
          <h2 className="text-base font-display font-semibold text-white">
            Prediction History Log ({filtered.length})
          </h2>
          {loading && <span className="text-xs text-slate-400">Syncing...</span>}
        </div>
        {filtered.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-400">
            No matching prediction records found.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-800/80 text-xs text-slate-400">
                  <th className="py-3 px-6 font-medium">ID</th>
                  <th className="py-3 px-4 font-medium">Audio Source</th>
                  <th className="py-3 px-4 font-medium">Emotion</th>
                  <th className="py-3 px-4 font-medium text-right">Confidence</th>
                  <th className="py-3 px-4 font-medium">Model</th>
                  <th className="py-3 px-4 font-medium text-right">Duration</th>
                  <th className="py-3 px-4 font-medium text-right">Latency</th>
                  <th className="py-3 px-6 font-medium text-right">Delete</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {filtered.map((p) => (
                  <tr key={p.id} className="hover:bg-slate-800/30 transition-colors">
                    <td className="py-3 px-6 font-mono tabular-nums text-xs text-slate-400">
                      #{p.id}
                    </td>
                    <td className="py-3 px-4">
                      <div className="font-mono text-xs text-slate-200 truncate max-w-[220px]">
                        {p.filename}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {p.source_type} · {new Date(p.created_at).toLocaleString()}
                      </div>
                    </td>
                    <td
                      className="py-3 px-4 font-semibold"
                      style={{ color: EMOTION_META[p.predicted_emotion].color }}
                    >
                      {p.predicted_emotion}
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-200">
                      {(p.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4 font-mono text-xs text-slate-300">{p.model_name}</td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-300">
                      {p.duration.toFixed(2)}s
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-400">
                      {p.processing_time.toFixed(1)} ms
                    </td>
                    <td className="py-3 px-6 text-right">
                      <button
                        type="button"
                        onClick={() => handleDeleteOne(p.id)}
                        aria-label={`Delete history record ${p.id}`}
                        className="p-1.5 text-slate-400 hover:text-red-400 rounded-md hover:bg-red-500/10 cursor-pointer"
                      >
                        <Trash2 className="w-4 h-4" aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};

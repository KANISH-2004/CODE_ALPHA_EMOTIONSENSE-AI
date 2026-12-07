import React, { useEffect, useRef } from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ClassProbability, EMOTION_META } from '../shared/types';

/**
 * Calibrated Viridis/Indigo-Cyan perceptual color ramp for spectrograms and MFCC heatmaps.
 */
function perceptualRamp(t: number): [number, number, number] {
  const v = Math.max(0, Math.min(1, t));
  if (v < 0.25) {
    const u = v / 0.25;
    return [
      Math.round(13 + u * 26),
      Math.round(18 + u * 22),
      Math.round(43 + u * 72),
    ];
  }
  if (v < 0.55) {
    const u = (v - 0.25) / 0.3;
    return [
      Math.round(39 + u * 50),
      Math.round(40 + u * 58),
      Math.round(115 + u * 92),
    ];
  }
  if (v < 0.82) {
    const u = (v - 0.55) / 0.27;
    return [
      Math.round(89 - u * 45),
      Math.round(98 + u * 94),
      Math.round(207 + u * 18),
    ];
  }
  const u = (v - 0.82) / 0.18;
  return [
    Math.round(44 + u * 206),
    Math.round(192 + u * 44),
    Math.round(225 - u * 140),
  ];
}

export const WaveformPlot: React.FC<{
  waveform: number[];
  accentColor?: string;
  height?: number;
}> = ({ waveform, accentColor = '#6366F1', height = 148 }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || waveform.length === 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = canvas.clientWidth || 560;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    // Subtle calibration gridlines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.10)';
    ctx.lineWidth = 1;
    const midY = height / 2;
    [0.2, 0.5, 0.8].forEach((ratio) => {
      ctx.beginPath();
      ctx.moveTo(0, height * ratio);
      ctx.lineTo(width, height * ratio);
      ctx.stroke();
    });

    // Draw mirrored symmetric amplitude bars
    const step = width / waveform.length;
    const barW = Math.max(1.5, step * 0.68);
    ctx.fillStyle = accentColor;

    for (let i = 0; i < waveform.length; i++) {
      const amp = Math.min(1, Math.abs(waveform[i]));
      const h = Math.max(2, amp * (height * 0.84));
      const x = i * step;
      const y = midY - h / 2;
      ctx.globalAlpha = 0.35 + amp * 0.65;
      ctx.fillRect(x, y, barW, h);
    }
    ctx.globalAlpha = 1;
  }, [waveform, accentColor, height]);

  return (
    <div className="w-full" data-testid="waveform-plot">
      <canvas
        ref={canvasRef}
        style={{ height }}
        className="w-full rounded-lg bg-[#090F1D] border border-slate-800/80 block"
      />
    </div>
  );
};

export const HeatmapCanvas: React.FC<{
  matrix: number[][];
  title: string;
  yAxisLabel: string;
  unitLabel: string;
  height?: number;
  testId?: string;
  perRowScale?: boolean;
}> = ({ matrix, title, yAxisLabel, unitLabel, height = 164, testId, perRowScale = false }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Compute real min / max for legend calibration
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (const row of matrix) {
    for (const v of row) {
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  }
  if (!Number.isFinite(minVal)) {
    minVal = 0;
    maxVal = 1;
  }
  const range = Math.max(1e-6, maxVal - minVal);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || matrix.length === 0 || matrix[0].length === 0) return;
    const rows = matrix.length;
    const cols = matrix[0].length;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = canvas.clientWidth || 480;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const cellW = width / cols;
    const cellH = height / rows;

    for (let r = 0; r < rows; r++) {
      // Invert Y so lower indices (low frequencies / C0) sit at bottom
      const drawY = (rows - 1 - r) * cellH;
      let rMin = minVal;
      let rRange = range;
      if (perRowScale) {
        let localMin = Infinity;
        let localMax = -Infinity;
        for (let c = 0; c < cols; c++) {
          const val = matrix[r][c];
          if (val < localMin) localMin = val;
          if (val > localMax) localMax = val;
        }
        rMin = localMin;
        rRange = Math.max(1e-6, localMax - localMin);
      }

      for (let c = 0; c < cols; c++) {
        const norm = (matrix[r][c] - rMin) / rRange;
        const [red, green, blue] = perceptualRamp(norm);
        ctx.fillStyle = `rgb(${red}, ${green}, ${blue})`;
        ctx.fillRect(c * cellW, drawY, Math.ceil(cellW), Math.ceil(cellH));
      }
    }
  }, [matrix, height, minVal, range, perRowScale]);

  return (
    <div className="space-y-2.5" data-testid={testId}>
      <div className="flex items-center justify-between gap-4">
        <div>
          <h4 className="text-sm font-semibold text-slate-100">{title}</h4>
          <p className="text-xs text-slate-400">{yAxisLabel}</p>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono tabular-nums text-slate-400">
          <span>{minVal.toFixed(1)}</span>
          <div
            className="w-16 h-2 rounded-sm"
            style={{
              background:
                'linear-gradient(90deg, rgb(13,18,43), rgb(65,65,155), rgb(44,192,225), rgb(250,236,85))',
            }}
          />
          <span>
            {maxVal.toFixed(1)} {unitLabel}
          </span>
        </div>
      </div>
      <canvas
        ref={canvasRef}
        style={{ height }}
        className="w-full rounded-lg border border-slate-800/80 block"
      />
    </div>
  );
};

export const EnergyDistributionChart: React.FC<{
  data: { timeSec: number; rms: number; zcr: number }[];
}> = ({ data }) => {
  return (
    <div className="h-[172px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 8, right: 16, left: -16, bottom: 2 }}>
          <defs>
            <linearGradient id="rmsGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#38BDF8" stopOpacity={0.38} />
              <stop offset="95%" stopColor="#38BDF8" stopOpacity={0.0} />
            </linearGradient>
            <linearGradient id="zcrGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#A855F7" stopOpacity={0.28} />
              <stop offset="95%" stopColor="#A855F7" stopOpacity={0.0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
          <XAxis
            dataKey="timeSec"
            interval="preserveStartEnd"
            minTickGap={38}
            tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }}
            tickFormatter={(v) => `${Number(v).toFixed(1)}s`}
            axisLine={{ stroke: '#1E293B' }}
            tickLine={false}
          />
          <YAxis
            tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }}
            axisLine={{ stroke: '#1E293B' }}
            tickLine={false}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: '#0E1525',
              borderColor: 'rgba(148,163,184,0.2)',
              borderRadius: '8px',
              fontSize: '12px',
              color: '#F1F5F9',
            }}
            labelFormatter={(v) => `Time: ${Number(v).toFixed(2)}s`}
          />
          <Area
            type="monotone"
            dataKey="rms"
            name="RMS Energy"
            stroke="#38BDF8"
            strokeWidth={2}
            fill="url(#rmsGrad)"
            isAnimationActive={false}
          />
          <Area
            type="monotone"
            dataKey="zcr"
            name="Zero Crossing Rate"
            stroke="#A855F7"
            strokeWidth={1.75}
            fill="url(#zcrGrad)"
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
};

export const ConfidenceBarChart: React.FC<{
  probabilities: ClassProbability[];
}> = ({ probabilities }) => {
  const chartData = probabilities.map((p) => ({
    emotion: p.emotion,
    pct: Number((p.probability * 100).toFixed(1)),
    color: EMOTION_META[p.emotion].color,
  }));

  return (
    <div className="h-[248px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={chartData}
          layout="vertical"
          margin={{ top: 4, right: 24, left: 10, bottom: 4 }}
        >
          <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="rgba(148,163,184,0.1)" />
          <XAxis
            type="number"
            domain={[0, 100]}
            tick={{ fill: '#94A3B8', fontSize: 11, fontFamily: 'JetBrains Mono' }}
            tickFormatter={(v) => `${v}%`}
            axisLine={{ stroke: '#1E293B' }}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="emotion"
            width={78}
            tick={{ fill: '#E2E8F0', fontSize: 12 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            cursor={{ fill: 'rgba(148,163,184,0.06)' }}
            contentStyle={{
              backgroundColor: '#0E1525',
              borderColor: 'rgba(148,163,184,0.2)',
              borderRadius: '8px',
              fontSize: '12px',
              color: '#F1F5F9',
            }}
            formatter={(value: unknown) => [`${Number(value).toFixed(1)}%`, 'Softmax Score']}
          />
          <Bar dataKey="pct" radius={[0, 6, 6, 0]} barSize={18}>
            {chartData.map((entry) => (
              <Cell key={entry.emotion} fill={entry.color} fillOpacity={0.9} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};

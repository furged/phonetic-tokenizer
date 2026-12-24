import { useState } from 'react'
import type {
  CurvePoint,
  EpochMetricRow,
  PairedRow,
  PerSeedRow,
  PipelineId,
  SummaryRow,
} from '../types/research'

const PIPELINE_COLORS: Record<PipelineId, string> = {
  roman: '#8c6b2a',
  devanagari: '#1a1916',
  phonetic: '#4f5d3b',
}

const PIPELINE_NAMES: Record<PipelineId, string> = {
  roman: 'Roman BPE',
  devanagari: 'Devanagari BPE',
  phonetic: 'Phonetic BPE',
}

export function MetricBarChart({
  title,
  subtitle,
  rows,
  metric,
  yMin,
  yMax,
}: {
  title: string
  subtitle: string
  rows: SummaryRow[]
  metric: 'bits_per_original_char' | 'bits_per_token'
  yMin: number
  yMax: number
}) {
  const [hovered, setHovered] = useState<PipelineId | null>(null)
  const order: PipelineId[] = ['roman', 'devanagari', 'phonetic']
  const w = 480
  const h = 250
  const pad = { top: 24, right: 20, bottom: 42, left: 56 }
  const innerW = w - pad.left - pad.right
  const innerH = h - pad.top - pad.bottom

  const yScale = (v: number) => pad.top + innerH - ((v - yMin) / (yMax - yMin)) * innerH
  const ticks = 4
  const tickValues = Array.from({ length: ticks + 1 }, (_, i) => yMin + ((yMax - yMin) * i) / ticks)

  return (
    <div className="panel">
      <div className="panel-header">
        <h4 className="panel-title">{title}</h4>
        <span className="panel-meta">LOWER IS BETTER ↓</span>
      </div>
      <p className="panel-meta" style={{ marginTop: 0, marginBottom: 8 }}>
        {subtitle}
      </p>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {tickValues.map((tv) => {
          const y = yScale(tv)
          return (
            <g key={tv}>
              <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#c8c2b4" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize="10" fontFamily="IBM Plex Mono" fill="#555046">
                {tv.toFixed(2)}
              </text>
            </g>
          )
        })}
        <line x1={pad.left} x2={pad.left} y1={pad.top} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />
        <line x1={pad.left} x2={w - pad.right} y1={h - pad.bottom} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />

        {order.map((p, idx) => {
          const row = rows.find((r) => r.pipeline === p)
          if (!row) return null
          const mean = metric === 'bits_per_original_char' ? row.bits_per_original_char_mean : row.bits_per_token_mean
          const sd = metric === 'bits_per_original_char' ? row.bits_per_original_char_std : row.bits_per_token_std
          const bandW = innerW / order.length
          const barW = 54
          const cx = pad.left + bandW * (idx + 0.5)
          const yTop = yScale(mean)
          const yBase = h - pad.bottom
          const yErrHi = yScale(mean + sd)
          const yErrLo = yScale(mean - sd)

          return (
            <g
              key={p}
              onMouseEnter={() => setHovered(p)}
              onMouseLeave={() => setHovered(null)}
              style={{ cursor: 'pointer' }}
            >
              <rect
                x={cx - barW / 2}
                y={yTop}
                width={barW}
                height={Math.max(2, yBase - yTop)}
                fill={PIPELINE_COLORS[p]}
                opacity={hovered === null || hovered === p ? 0.9 : 0.45}
                stroke="#1a1916"
                strokeWidth="1"
              />
              {/* Error bar (mean +- SD) */}
              <line x1={cx} x2={cx} y1={yErrHi} y2={yErrLo} stroke="#9e3b33" strokeWidth="1.5" />
              <line x1={cx - 6} x2={cx + 6} y1={yErrHi} y2={yErrHi} stroke="#9e3b33" strokeWidth="1.5" />
              <line x1={cx - 6} x2={cx + 6} y1={yErrLo} y2={yErrLo} stroke="#9e3b33" strokeWidth="1.5" />

              <text x={cx} y={yTop - 7} textAnchor="middle" fontSize="10.5" fontFamily="IBM Plex Mono" fontWeight="600" fill="#1a1916">
                {mean.toFixed(4)}
              </text>
              <text x={cx} y={h - pad.bottom + 16} textAnchor="middle" fontSize="11" fontFamily="IBM Plex Mono" fill="#1a1916">
                {PIPELINE_NAMES[p]}
              </text>
            </g>
          )
        })}
      </svg>
      <div className="panel-meta" style={{ minHeight: 18, marginTop: 4 }}>
        {hovered
          ? (() => {
              const r = rows.find((x) => x.pipeline === hovered)!
              const m = metric === 'bits_per_original_char' ? r.bits_per_original_char_mean : r.bits_per_token_mean
              const s = metric === 'bits_per_original_char' ? r.bits_per_original_char_std : r.bits_per_token_std
              return `${PIPELINE_NAMES[hovered]}: ${m.toFixed(6)} ± ${s.toFixed(6)} (4-seed mean ± sample SD)`
            })()
          : 'Hover a bar to inspect 6-decimal mean ± sample SD.'}
      </div>
    </div>
  )
}

export function PairedDiffChart({ paired }: { paired: PairedRow[] }) {
  const [hoveredSeed, setHoveredSeed] = useState<number | null>(null)
  const w = 480
  const h = 230
  const pad = { top: 24, right: 20, bottom: 38, left: 60 }
  const innerW = w - pad.left - pad.right
  const innerH = h - pad.top - pad.bottom
  const yMin = 0
  const yMax = 0.008
  const yScale = (v: number) => pad.top + innerH - ((v - yMin) / (yMax - yMin)) * innerH

  return (
    <div className="panel">
      <div className="panel-header">
        <h4 className="panel-title">Paired Difference: Devanagari − Phonetic (Bits/Char)</h4>
        <span className="panel-meta">POSITIVE = PHONETIC LOWER</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.002, 0.004, 0.006, 0.008].map((tv) => {
          const y = yScale(tv)
          return (
            <g key={tv}>
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={y}
                y2={y}
                stroke={tv === 0 ? '#1a1916' : '#c8c2b4'}
                strokeDasharray={tv === 0 ? undefined : '3 3'}
              />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize="10" fontFamily="IBM Plex Mono" fill="#555046">
                {tv.toFixed(3)}
              </text>
            </g>
          )
        })}
        <line x1={pad.left} x2={pad.left} y1={pad.top} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />

        {paired.map((row, idx) => {
          const bandW = innerW / paired.length
          const cx = pad.left + bandW * (idx + 0.5)
          const y = yScale(row.difference)
          return (
            <g
              key={row.seed}
              onMouseEnter={() => setHoveredSeed(row.seed)}
              onMouseLeave={() => setHoveredSeed(null)}
              style={{ cursor: 'pointer' }}
            >
              <rect
                x={cx - 22}
                y={y}
                width={44}
                height={yScale(0) - y}
                fill="#4f5d3b"
                opacity={hoveredSeed === null || hoveredSeed === row.seed ? 0.9 : 0.45}
                stroke="#1a1916"
              />
              <text x={cx} y={y - 6} textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono" fill="#1a1916">
                +{row.difference.toFixed(4)}
              </text>
              <text x={cx} y={h - pad.bottom + 16} textAnchor="middle" fontSize="10.5" fontFamily="IBM Plex Mono" fill="#1a1916">
                Seed {row.seed}
              </text>
            </g>
          )
        })}
      </svg>
      <div className="panel-meta" style={{ minHeight: 18 }}>
        {hoveredSeed !== null
          ? (() => {
              const r = paired.find((x) => x.seed === hoveredSeed)!
              return `Seed ${r.seed}: Dev ${r.devanagari_bpc.toFixed(6)} vs Pho ${r.phonetic_bpc.toFixed(6)} (Δ = +${r.difference.toFixed(6)}, -${r.relative_reduction_pct.toFixed(3)}%)`
            })()
          : 'All four seeds share the same 10K test split; Phonetic is lower in all four runs.'}
      </div>
    </div>
  )
}

export function PerSeedLineChart({
  perSeed,
  metric,
}: {
  perSeed: PerSeedRow[]
  metric: 'bits_per_original_char' | 'bits_per_token'
}) {
  const seeds = [42, 17, 23, 101]
  const pipelines: PipelineId[] = ['roman', 'devanagari', 'phonetic']
  const vals = perSeed.map((r) => r[metric])
  const yMin = Math.floor((Math.min(...vals) - 0.02) * 100) / 100
  const yMax = Math.ceil((Math.max(...vals) + 0.02) * 100) / 100

  const w = 480
  const h = 230
  const pad = { top: 22, right: 20, bottom: 38, left: 56 }
  const innerW = w - pad.left - pad.right
  const innerH = h - pad.top - pad.bottom
  const xScale = (idx: number) => pad.left + (innerW * (idx + 0.5)) / seeds.length
  const yScale = (v: number) => pad.top + innerH - ((v - yMin) / (yMax - yMin)) * innerH

  return (
    <div className="panel">
      <div className="panel-header">
        <h4 className="panel-title">
          Per-Seed {metric === 'bits_per_original_char' ? 'Bits / Original Roman Char' : 'Bits / Token'}
        </h4>
        <span className="panel-meta">SEEDS 42, 17, 23, 101</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const tv = yMin + (yMax - yMin) * t
          const y = yScale(tv)
          return (
            <g key={t}>
              <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#c8c2b4" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize="10" fontFamily="IBM Plex Mono" fill="#555046">
                {tv.toFixed(2)}
              </text>
            </g>
          )
        })}
        <line x1={pad.left} x2={pad.left} y1={pad.top} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />
        <line x1={pad.left} x2={w - pad.right} y1={h - pad.bottom} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />

        {pipelines.map((p) => {
          const pts = seeds
            .map((s, idx) => {
              const row = perSeed.find((r) => r.seed === s && r.pipeline === p)
              return row ? { x: xScale(idx), y: yScale(row[metric]), val: row[metric], seed: s } : null
            })
            .filter((x): x is { x: number; y: number; val: number; seed: number } => x !== null)

          return (
            <g key={p}>
              <polyline
                fill="none"
                stroke={PIPELINE_COLORS[p]}
                strokeWidth="2"
                points={pts.map((pt) => `${pt.x},${pt.y}`).join(' ')}
              />
              {pts.map((pt) => (
                <circle key={pt.seed} cx={pt.x} cy={pt.y} r="4" fill={PIPELINE_COLORS[p]} stroke="#f7f4ec" strokeWidth="1.2">
                  <title>{`${PIPELINE_NAMES[p]} (Seed ${pt.seed}): ${pt.val.toFixed(6)}`}</title>
                </circle>
              ))}
            </g>
          )
        })}

        {seeds.map((s, idx) => (
          <text
            key={s}
            x={xScale(idx)}
            y={h - pad.bottom + 16}
            textAnchor="middle"
            fontSize="10.5"
            fontFamily="IBM Plex Mono"
            fill="#1a1916"
          >
            Seed {s}
          </text>
        ))}
      </svg>
      <div className="btn-group" style={{ marginTop: 4 }}>
        {pipelines.map((p) => (
          <span key={p} className="panel-meta" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
            <span style={{ width: 10, height: 10, background: PIPELINE_COLORS[p], display: 'inline-block', border: '1px solid #1a1916' }} />
            {PIPELINE_NAMES[p]}
          </span>
        ))}
      </div>
    </div>
  )
}

export function TrainingLossChart({
  curves,
  selectedSeed,
}: {
  curves: Record<PipelineId, CurvePoint[]>
  selectedSeed: number
}) {
  const pipelines: PipelineId[] = ['roman', 'devanagari', 'phonetic']
  const allPts = pipelines.flatMap((p) => curves[p] ?? [])
  const maxStep = Math.max(...allPts.map((pt) => pt.step), 1)
  const minLoss = Math.floor(Math.min(...allPts.map((pt) => pt.loss)) * 10) / 10
  const maxLoss = Math.ceil(Math.max(...allPts.map((pt) => pt.loss)) * 10) / 10

  const w = 680
  const h = 260
  const pad = { top: 20, right: 20, bottom: 38, left: 54 }
  const innerW = w - pad.left - pad.right
  const innerH = h - pad.top - pad.bottom

  const xScale = (step: number) => pad.left + (step / maxStep) * innerW
  const yScale = (loss: number) => pad.top + innerH - ((loss - minLoss) / (maxLoss - minLoss)) * innerH

  return (
    <div className="panel">
      <div className="panel-header">
        <h4 className="panel-title">Smoothed Training Loss Trajectory (Seed {selectedSeed})</h4>
        <span className="panel-meta">50-BATCH MOVING AVERAGE (NATS/TOKEN)</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const tv = minLoss + (maxLoss - minLoss) * t
          const y = yScale(tv)
          return (
            <g key={t}>
              <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#c8c2b4" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize="10" fontFamily="IBM Plex Mono" fill="#555046">
                {tv.toFixed(1)}
              </text>
            </g>
          )
        })}
        <line x1={pad.left} x2={pad.left} y1={pad.top} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />
        <line x1={pad.left} x2={w - pad.right} y1={h - pad.bottom} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />

        {pipelines.map((p) => {
          const pts = curves[p] ?? []
          return (
            <polyline
              key={p}
              fill="none"
              stroke={PIPELINE_COLORS[p]}
              strokeWidth="1.9"
              points={pts.map((pt) => `${xScale(pt.step)},${yScale(pt.loss)}`).join(' ')}
            />
          )
        })}

        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const step = Math.round(maxStep * t)
          const x = xScale(step)
          return (
            <text
              key={t}
              x={x}
              y={h - pad.bottom + 16}
              textAnchor="middle"
              fontSize="10"
              fontFamily="IBM Plex Mono"
              fill="#555046"
            >
              {step}
            </text>
          )
        })}
      </svg>
      <div className="btn-group" style={{ marginTop: 4 }}>
        {pipelines.map((p) => (
          <span key={p} className="panel-meta" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
            <span style={{ width: 10, height: 10, background: PIPELINE_COLORS[p], display: 'inline-block', border: '1px solid #1a1916' }} />
            {PIPELINE_NAMES[p]}
          </span>
        ))}
      </div>
    </div>
  )
}

export function EpochLossChart({
  epochRows,
  selectedSeed,
}: {
  epochRows: EpochMetricRow[]
  selectedSeed: number
}) {
  const rows = epochRows.filter((r) => r.seed === selectedSeed)
  const pipelines: PipelineId[] = ['roman', 'devanagari', 'phonetic']
  const losses = rows.map((r) => r.train_loss)
  const yMin = Math.floor(Math.min(...losses) * 10) / 10
  const yMax = Math.ceil(Math.max(...losses) * 10) / 10

  const w = 480
  const h = 260
  const pad = { top: 20, right: 20, bottom: 38, left: 54 }
  const innerW = w - pad.left - pad.right
  const innerH = h - pad.top - pad.bottom
  const xScale = (epoch: number) => pad.left + ((epoch - 1) / 4) * innerW
  const yScale = (loss: number) => pad.top + innerH - ((loss - yMin) / (yMax - yMin)) * innerH

  return (
    <div className="panel">
      <div className="panel-header">
        <h4 className="panel-title">Epoch-Wise Training Loss (Seed {selectedSeed})</h4>
        <span className="panel-meta">EPOCHS 1–5 (NATS/TOKEN)</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const tv = yMin + (yMax - yMin) * t
          const y = yScale(tv)
          return (
            <g key={t}>
              <line x1={pad.left} x2={w - pad.right} y1={y} y2={y} stroke="#c8c2b4" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize="10" fontFamily="IBM Plex Mono" fill="#555046">
                {tv.toFixed(1)}
              </text>
            </g>
          )
        })}
        <line x1={pad.left} x2={pad.left} y1={pad.top} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />
        <line x1={pad.left} x2={w - pad.right} y1={h - pad.bottom} y2={h - pad.bottom} stroke="#1a1916" strokeWidth="1.2" />

        {pipelines.map((p) => {
          const pts = rows.filter((r) => r.pipeline === p).sort((a, b) => a.epoch - b.epoch)
          return (
            <g key={p}>
              <polyline
                fill="none"
                stroke={PIPELINE_COLORS[p]}
                strokeWidth="2"
                points={pts.map((pt) => `${xScale(pt.epoch)},${yScale(pt.train_loss)}`).join(' ')}
              />
              {pts.map((pt) => (
                <circle key={pt.epoch} cx={xScale(pt.epoch)} cy={yScale(pt.train_loss)} r="3.8" fill={PIPELINE_COLORS[p]} stroke="#f7f4ec">
                  <title>{`${PIPELINE_NAMES[p]} Epoch ${pt.epoch}: ${pt.train_loss.toFixed(5)} nats/token`}</title>
                </circle>
              ))}
            </g>
          )
        })}

        {[1, 2, 3, 4, 5].map((ep) => (
          <text
            key={ep}
            x={xScale(ep)}
            y={h - pad.bottom + 16}
            textAnchor="middle"
            fontSize="10.5"
            fontFamily="IBM Plex Mono"
            fill="#1a1916"
          >
            Ep {ep}
          </text>
        ))}
      </svg>
      <p className="panel-meta" style={{ marginTop: 4, marginBottom: 0 }}>
        Note: Held-out test evaluation (bits/token, bits/char) is recorded only at Epoch 5 in <code>epoch_metrics_*.csv</code>.
      </p>
    </div>
  )
}

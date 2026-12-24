import { useEffect, useState } from 'react'
import type { PipelineId, VerifiedResultsData } from '../types/research'
import {
  EpochLossChart,
  MetricBarChart,
  PairedDiffChart,
  PerSeedLineChart,
  TrainingLossChart,
} from './Charts'

type ResultsTab = 'aggregate' | 'per_seed' | 'curves'

const PIPELINE_LABELS: Record<PipelineId, string> = {
  roman: 'Roman BPE',
  devanagari: 'Devanagari BPE',
  phonetic: 'Phonetic BPE (Epitran IPA)',
}

export function ResultsSection() {
  const [data, setData] = useState<VerifiedResultsData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [view, setView] = useState<ResultsTab>('aggregate')
  const [selectedSeed, setSelectedSeed] = useState<number>(42)

  useEffect(() => {
    fetch('/data/verified_results.json')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load results'))
  }, [])

  if (error) {
    return <div className="notice notice--warn">Failed to load verified results: {error}</div>
  }
  if (!data) {
    return <div className="panel">Loading verified four-seed results...</div>
  }

  const cfg = data.experiment_config
  const seeds = cfg.seeds
  const meanDiff =
    data.paired.reduce((acc, r) => acc + r.difference, 0) / data.paired.length
  const meanRelPct =
    data.paired.reduce((acc, r) => acc + r.relative_reduction_pct, 0) / data.paired.length

  return (
    <section aria-label="Experimental Results">
      <div className="section-header">
        <div>
          <div className="section-kicker">SECTION 02 · VERIFIED FOUR-SEED BENCHMARK</div>
          <h2 className="section-heading">Experimental Results &amp; Training Trajectories</h2>
        </div>
        <div className="btn-group">
          <button
            type="button"
            className={`btn ${view === 'aggregate' ? 'btn--active' : ''}`}
            onClick={() => setView('aggregate')}
          >
            AGGREGATE (4-SEED)
          </button>
          <button
            type="button"
            className={`btn ${view === 'per_seed' ? 'btn--active' : ''}`}
            onClick={() => setView('per_seed')}
          >
            PER-SEED &amp; PAIRED
          </button>
          <button
            type="button"
            className={`btn ${view === 'curves' ? 'btn--active' : ''}`}
            onClick={() => setView('curves')}
          >
            TRAINING CURVES
          </button>
        </div>
      </div>

      {/* Experimental setup strip */}
      <div className="stat-strip" style={{ marginBottom: 14 }}>
        <div className="stat-box">
          <div className="stat-label">Corpus Sample</div>
          <div className="stat-value">{cfg.sample_lines.toLocaleString()}</div>
          <div className="stat-sub">
            {cfg.train_lines.toLocaleString()} train / {cfg.test_lines.toLocaleString()} test
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Shared Test Denominator</div>
          <div className="stat-value">{cfg.original_roman_test_characters.toLocaleString()}</div>
          <div className="stat-sub">Original Roman test chars</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Model Scale</div>
          <div className="stat-value">{(cfg.trainable_parameters / 1e6).toFixed(2)}M</div>
          <div className="stat-sub">
            {cfg.n_layers}L / {cfg.n_heads}H / {cfg.n_embed}d · {cfg.epochs} epochs
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Devanagari − Phonetic</div>
          <div className="stat-value">+{meanDiff.toFixed(6)}</div>
          <div className="stat-sub">
            ~{meanRelPct.toFixed(3)}% lower bits/orig char (4-seed mean)
          </div>
        </div>
      </div>

      {view === 'aggregate' && (
        <div>
          <div className="grid-2" style={{ marginBottom: 14 }}>
            <MetricBarChart
              title="Bits per Original Roman Character (Shared Denominator)"
              subtitle="Primary cross-tokenizer metric: total test cross-entropy (nats) / (ln 2 × 999,457 chars)."
              rows={data.summary}
              metric="bits_per_original_char"
              yMin={2.05}
              yMax={2.30}
            />
            <MetricBarChart
              title="Bits per Token (Tokenizer-Dependent)"
              subtitle="Secondary metric: total test cross-entropy (nats) / (ln 2 × scored tokens). Not a common-unit comparison."
              rows={data.summary}
              metric="bits_per_token"
              yMin={5.4}
              yMax={6.2}
            />
          </div>

          <div className="grid-2">
            <div className="panel">
              <div className="panel-header">
                <h4 className="panel-title">Four-Seed Aggregate Table (Mean ± Sample SD)</h4>
                <span className="panel-meta">ddof = 1 · n = 4 seeds</span>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Representation</th>
                      <th className="num">Bits / Token</th>
                      <th className="num">Bits / Orig Char</th>
                      <th className="num">Scored Test Tokens</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(['roman', 'devanagari', 'phonetic'] as PipelineId[]).map((p) => {
                      const row = data.summary.find((r) => r.pipeline === p)!
                      return (
                        <tr key={p}>
                          <td><strong>{PIPELINE_LABELS[p]}</strong></td>
                          <td className="num">
                            {row.bits_per_token_mean.toFixed(6)} ± {row.bits_per_token_std.toFixed(6)}
                          </td>
                          <td className="num">
                            <strong>{row.bits_per_original_char_mean.toFixed(6)}</strong> ±{' '}
                            {row.bits_per_original_char_std.toFixed(6)}
                          </td>
                          <td className="num">{row.test_tokens_scored.toLocaleString()}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel panel--muted">
              <div className="panel-header">
                <h4 className="panel-title">Interpretation &amp; Scope</h4>
                <span className="panel-meta">CAUTIOUS READING</span>
              </div>
              <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 6 }}>
                <li>
                  <strong>Shared-denominator metric:</strong> Phonetic BPE achieved the lowest mean bits per original Roman character (<code>2.150938</code>), vs. Devanagari BPE (<code>2.154471</code>) and Roman BPE (<code>2.254790</code>).
                </li>
                <li>
                  <strong>Why bits/token differs:</strong> Devanagari BPE has the lowest bits/token (<code>5.621286</code>) partly because it segments the 10K test set into more tokens (<code>383,062</code> vs. <code>370,278</code> for Phonetic).
                </li>
                <li>
                  <strong>Small margin:</strong> The mean paired difference between Devanagari and Phonetic on bits/original char is <code>0.003533</code> (~<code>0.164%</code>).
                </li>
                <li>
                  <strong>What this does not establish:</strong> Because Phonetic BPE depends on upstream Devanagari normalization, this result describes the complete preprocessing pipeline rather than proving phonetic tokenization is universally superior.
                </li>
              </ul>
            </div>
          </div>
        </div>
      )}

      {view === 'per_seed' && (
        <div>
          <div className="grid-2" style={{ marginBottom: 14 }}>
            <PerSeedLineChart perSeed={data.per_seed} metric="bits_per_original_char" />
            <PairedDiffChart paired={data.paired} />
          </div>

          <div className="panel">
            <div className="panel-header">
              <h4 className="panel-title">All Twelve Final Runs (4 Seeds × 3 Representations)</h4>
              <span className="panel-meta">SHARED 10,000-LINE TEST SPLIT</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Seed</th>
                    <th>Run Tag</th>
                    <th>Representation</th>
                    <th className="num">Bits / Token</th>
                    <th className="num">Bits / Orig Char</th>
                    <th className="num">Test Tokens</th>
                    <th className="num">Test CE (nats)</th>
                  </tr>
                </thead>
                <tbody>
                  {data.per_seed.map((r) => (
                    <tr key={`${r.seed}-${r.pipeline}`}>
                      <td className="mono">{r.seed}</td>
                      <td className="mono">{r.run_tag}</td>
                      <td>{PIPELINE_LABELS[r.pipeline]}</td>
                      <td className="num">{r.bits_per_token.toFixed(6)}</td>
                      <td className="num">{r.bits_per_original_char.toFixed(6)}</td>
                      <td className="num">{r.test_tokens_scored.toLocaleString()}</td>
                      <td className="num">{r.test_cross_entropy_nats.toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {view === 'curves' && (
        <div>
          <div className="panel" style={{ marginBottom: 14, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
            <div>
              <strong>Select Random Seed:</strong>{' '}
              <span className="panel-meta">
                Inspect batch-level smoothed training loss and epoch-wise training loss for each run.
              </span>
            </div>
            <div className="btn-group">
              {seeds.map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`btn btn--sm ${selectedSeed === s ? 'btn--active' : ''}`}
                  onClick={() => setSelectedSeed(s)}
                >
                  SEED {s}
                </button>
              ))}
            </div>
          </div>

          <div className="grid-2">
            <TrainingLossChart
              curves={data.training_curves[String(selectedSeed)]}
              selectedSeed={selectedSeed}
            />
            <EpochLossChart epochRows={data.epoch_metrics} selectedSeed={selectedSeed} />
          </div>
        </div>
      )}
    </section>
  )
}

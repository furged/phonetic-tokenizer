import { useState } from 'react'

interface StageInfo {
  id: number
  title: string
  summary: string
  why: string
  script: string
  artifacts: string[]
}

const STAGES: StageInfo[] = [
  {
    id: 1,
    title: 'Dataset Selection',
    summary: 'Reservoir-sample 100,000 lines from the Roman-script L3Cube-HingCorpus archive using seed 42.',
    why: 'Creates a manageable, reproducible Hinglish corpus slice with natural Romanized spelling variation and English code-switching.',
    script: 'data/create_split_100k.py',
    artifacts: ['data/processed/train_100k.txt (gitignored)'],
  },
  {
    id: 2,
    title: 'Text Preprocessing & Aligned Split',
    summary: 'Freeze a 90,000-line training split and 10,000-line held-out test split (999,457 original Roman characters).',
    why: 'Ensures all three tokenizers and all four random seeds are trained and evaluated on identical aligned source rows.',
    script: 'data/create_split_100k.py',
    artifacts: ['data/processed/split_train_100k.txt', 'data/processed/split_test_100k.txt'],
  },
  {
    id: 3,
    title: 'Script Normalization (95% Target)',
    summary: 'Extract 56,170 word types, select top 12,679 types targeting ~95% occurrence coverage, and classify/map via GPT-4.1-mini with up to 5 context examples per word.',
    why: 'Epitran hin-Deva requires Devanagari input; direct Roman-to-eSpeak was rejected in earlier experiments due to language-switch markers.',
    script: 'normalize_full_95pct.py · generate_final_corpora.py',
    artifacts: ['results/normalization_95pct.csv', 'results/normalization_95pct_usage.csv'],
  },
  {
    id: 4,
    title: 'Tokenizer Construction',
    summary: 'Apply 5,345 Hindi->Devanagari mappings (Devanagari path), then Epitran 1.36.0 hin-Deva on Devanagari spans (Phonetic path), and train three independent Hugging Face BPE tokenizers (vocab 2,000).',
    why: 'Isolates representation differences while holding vocabulary budget (2,000) and special tokens (<PAD>, <UNK>, <BOS>, <EOS>) constant.',
    script: 'generate_final_corpora.py · experiments/train_comparison.py',
    artifacts: ['results/tokenizers/tokenizer_{roman,devanagari,phonetic}_{run_tag}.json (gitignored)'],
  },
  {
    id: 5,
    title: 'Model Training',
    summary: 'Train matched 4-layer nanoGPT-style decoder-only Transformers (1,338,576 parameters) from scratch for 5 epochs per representation.',
    why: 'From-scratch training with identical hyperparameters prevents pretrained orthographic bias from confounding tokenizer comparisons.',
    script: 'experiments/train_comparison.py · model/nanogpt.py',
    artifacts: ['results/metrics/batch_loss_{pipeline}_{run_tag}.csv', 'results/metrics/epoch_metrics_{pipeline}_{run_tag}.csv'],
  },
  {
    id: 6,
    title: 'Evaluation',
    summary: 'Score held-out 10K test cross-entropy (nats) at Epoch 5 and compute both bits/token and bits/original Roman character (denominator: 999,457).',
    why: 'Bits/original Roman character provides a tokenizer-independent shared unit across Roman, Devanagari, and Phonetic representations.',
    script: 'experiments/train_comparison.py',
    artifacts: ['results/comparison_{run_tag}.json', 'results/comparison_{run_tag}.csv'],
  },
  {
    id: 7,
    title: 'Multi-Seed Comparison',
    summary: 'Repeat across seeds 42 (100k_final_epitran), 17 (100k_seed17), 23 (100k_seed23), and 101 (100k_seed101), then aggregate mean ± sample SD (ddof=1).',
    why: 'Quantifies run-to-run initialization variance across the three pipelines on the aligned test set.',
    script: 'experiments/train_comparison_multiseed.py · analyze_final_results.py',
    artifacts: ['results/final_analysis/summary_mean_std.csv', 'results/final_analysis/per_seed_metrics.csv'],
  },
]

export function MethodSection() {
  const [activeStage, setActiveStage] = useState<number>(3)
  const stage = STAGES.find((s) => s.id === activeStage) ?? STAGES[0]

  return (
    <section aria-label="Methodology">
      <div className="section-header">
        <div>
          <div className="section-kicker">SECTION 03 · EXPERIMENTAL DESIGN</div>
          <h2 className="section-heading">Methodology, Pipelines &amp; Reproducibility</h2>
        </div>
        <div className="section-note">Click any stage (01–07) to inspect its script &amp; artifacts</div>
      </div>

      {/* Three Pipelines Comparison Strip */}
      <div className="grid-3" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Path A · Roman BPE</h3>
            <span className="pixel-badge">BASELINE</span>
          </div>
          <div className="mono" style={{ fontSize: 12 }}>
            Romanized Hinglish → Hugging Face BPE (2,000)
          </div>
        </div>
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Path B · Devanagari BPE</h3>
            <span className="pixel-badge">SCRIPT NORM</span>
          </div>
          <div className="mono" style={{ fontSize: 12 }}>
            5,345 Hindi mappings → Mixed Devanagari/Roman → BPE (2,000)
          </div>
        </div>
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Path C · Phonetic BPE</h3>
            <span className="pixel-badge pixel-badge--olive">EPITRAN IPA</span>
          </div>
          <div className="mono" style={{ fontSize: 12 }}>
            Devanagari-normalized → Epitran (hin-Deva) IPA → BPE (2,000)
          </div>
        </div>
      </div>

      <div className="method-layout" style={{ marginBottom: 14 }}>
        {/* Interactive Stage Selector */}
        <div>
          {STAGES.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => setActiveStage(s.id)}
              className={`stage-btn ${activeStage === s.id ? 'stage-btn--active' : ''}`}
            >
              <span>
                <strong className="mono">0{s.id}.</strong> {s.title}
              </span>
              <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                {activeStage === s.id ? 'OPEN' : '->'}
              </span>
            </button>
          ))}
        </div>

        {/* Stage Inspector */}
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              Stage 0{stage.id} / {stage.title}
            </h3>
            <span className="panel-meta">VERIFIED IN REPO</span>
          </div>
          <p style={{ marginTop: 0 }}>{stage.summary}</p>
          <div className="notice" style={{ marginBottom: 12 }}>
            <strong>Why this stage matters:</strong> {stage.why}
          </div>
          <div className="grid-2">
            <div className="trace-stage">
              <div className="trace-stage-label">
                <span>Implementing Script(s)</span>
              </div>
              <div className="trace-stage-text" style={{ fontSize: 12 }}>
                {stage.script}
              </div>
            </div>
            <div className="trace-stage">
              <div className="trace-stage-label">
                <span>Produced Artifacts</span>
              </div>
              <div className="trace-stage-text" style={{ fontSize: 12 }}>
                {stage.artifacts.join('\n')}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Model Configuration & Reproducibility */}
      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Matched Transformer Architecture</h3>
            <span className="panel-meta">model/nanogpt.py</span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <tbody>
                <tr><td>Architecture</td><td className="mono">Custom nanoGPT-style decoder-only Transformer</td></tr>
                <tr><td>Layers / Heads / Embed Dim</td><td className="mono">4 layers / 4 heads / 128 dim (512 FFN)</td></tr>
                <tr><td>Context Length</td><td className="mono">256 tokens (sentence-bounded chunks)</td></tr>
                <tr><td>Trainable Parameters</td><td className="mono">1,338,576 (~1.34M)</td></tr>
                <tr><td>Tokenizer &amp; Vocab Size</td><td className="mono">Hugging Face BPE · 2,000 target vocab</td></tr>
                <tr><td>Optimizer &amp; Schedule</td><td className="mono">Adam · lr=3e-4 · batch=32 · dropout=0.1 · 5 epochs</td></tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Reproducibility &amp; Final Run Tags</h3>
            <span className="panel-meta">4 SEEDS</span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Seed</th>
                  <th>Run Tag</th>
                  <th>Result JSON</th>
                </tr>
              </thead>
              <tbody>
                <tr><td className="mono">42</td><td className="mono">100k_final_epitran</td><td className="mono">results/comparison_100k_final_epitran.json</td></tr>
                <tr><td className="mono">17</td><td className="mono">100k_seed17</td><td className="mono">results/comparison_100k_seed17.json</td></tr>
                <tr><td className="mono">23</td><td className="mono">100k_seed23</td><td className="mono">results/comparison_100k_seed23.json</td></tr>
                <tr><td className="mono">101</td><td className="mono">100k_seed101</td><td className="mono">results/comparison_100k_seed101.json</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  )
}

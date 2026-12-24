import { useEffect, useState } from 'react'
import { apiUrl } from '../config/api'
import type {
  HealthResponse,
  PipelineId,
  PipelineTokenizeResult,
  TokenizeCompareResponse,
  TokenizeSingleResponse,
  VocabLookupResponse,
  WordBreakdownItem,
} from '../types/research'

interface PlaygroundSectionProps {
  health: HealthResponse | null
  backendError: string | null
}

const EXAMPLES: Array<{ label: string; tag: string; text: string }> = [
  {
    label: 'Mixed Hinglish (Prompt)',
    tag: 'MIXED',
    text: 'mera naam anushka hai aur mujhe machine learning pasand hai',
  },
  {
    label: 'Roman Hindi',
    tag: 'ROMAN',
    text: 'aaj mausam bahut accha hai aur hum sab chai peene ja rahe hain',
  },
  {
    label: 'Devanagari Hindi',
    tag: 'DEVA',
    text: 'नमस्ते भारत आज मौसम बहुत अच्छा है',
  },
  {
    label: 'Spelling Variants',
    tag: 'VARIANTS',
    text: 'kya kuch accha aur kuchh acha dono same hai ya alag',
  },
]

const PIPELINE_META: Record<PipelineId, { name: string; desc: string }> = {
  roman: {
    name: 'Roman BPE',
    desc: 'Operates directly on original Romanized Hinglish text.',
  },
  devanagari: {
    name: 'Devanagari BPE',
    desc: 'Applies 5,345 Hindi-to-Devanagari mappings; retains unmapped/English text.',
  },
  phonetic: {
    name: 'Phonetic BPE',
    desc: 'Devanagari normalization -> Epitran (hin-Deva) IPA on Devanagari spans -> BPE.',
  },
}

export function PlaygroundSection({ health, backendError }: PlaygroundSectionProps) {
  const [text, setText] = useState(EXAMPLES[0].text)
  const [pipeline, setPipeline] = useState<PipelineId>('phonetic')
  const [compareAll, setCompareAll] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [singleData, setSingleData] = useState<TokenizeSingleResponse | null>(null)
  const [compareData, setCompareData] = useState<TokenizeCompareResponse | null>(null)

  // Optional vocab lookup when BPE tokenizer is loaded
  const [vocabQuery, setVocabQuery] = useState('')
  const [vocabMatches, setVocabMatches] = useState<Array<{ token: string; id: number }> | null>(null)
  const [vocabError, setVocabError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    const timer = setTimeout(async () => {
      setLoading(true)
      setError(null)
      try {
        const res = await fetch(apiUrl('/api/tokenize'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text,
            pipeline,
            compare_all: compareAll,
          }),
        })
        if (!res.ok) {
          throw new Error(`Backend returned HTTP ${res.status}`)
        }
        const data = await res.json()
        if (cancelled) return
        if (data.mode === 'compare_all') {
          setCompareData(data)
          setSingleData(null)
        } else {
          setSingleData(data)
          setCompareData(null)
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to reach tokenizer backend.')
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }, 180)

    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [text, pipeline, compareAll])

  async function handleVocabSearch(e: React.FormEvent) {
    e.preventDefault()
    if (!vocabQuery.trim()) return
    setVocabError(null)
    try {
      const res = await fetch(
        apiUrl(
          `/api/vocab-lookup?pipeline=${encodeURIComponent(pipeline)}&query=${encodeURIComponent(
            vocabQuery.trim(),
          )}`,
        ),
      )
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail || `HTTP ${res.status}`)
      }
      const data: VocabLookupResponse = await res.json()
      setVocabMatches(data.matches)
    } catch (err) {
      setVocabMatches(null)
      setVocabError(err instanceof Error ? err.message : 'Lookup failed')
    }
  }

  const wordBreakdown: WordBreakdownItem[] =
    (compareAll ? compareData?.word_breakdown : singleData?.word_breakdown) ?? []

  const anyBpeMissing = health
    ? !Object.values(health.bpe_tokenizers_loaded).every(Boolean)
    : false

  return (
    <section aria-label="Tokenizer Playground">
      <div className="section-header">
        <div>
          <div className="section-kicker">SECTION 01 · INTERACTIVE PIPELINE</div>
          <h2 className="section-heading">Tokenizer &amp; Phonetic Representation Playground</h2>
        </div>
        <div className="section-note">
          {health
            ? `Loaded ${health.hindi_mappings_loaded.toLocaleString()} Hindi mappings · Epitran ${health.epitran_lang}`
            : 'Connecting to Python backend...'}
        </div>
      </div>

      {backendError && (
        <div className="notice notice--warn" style={{ marginBottom: 14 }}>
          <strong>Backend unreachable:</strong> {backendError}. Start the FastAPI server (`backend/.venv/Scripts/uvicorn backend.app:app --port 8000`) to run live Devanagari normalization and Epitran IPA conversion.
        </div>
      )}

      {anyBpeMissing && !backendError && (
        <div className="notice notice--neutral" style={{ marginBottom: 14 }}>
          <strong>Artifact status:</strong> Live Devanagari normalization (<code>results/normalization_95pct.csv</code>) and Epitran <code>hin-Deva</code> IPA conversion are running directly from the project code. Trained Hugging Face BPE files (<code>results/tokenizers/tokenizer_*_100k_final_epitran.json</code>) are gitignored and absent from this repository clone, so BPE token IDs are omitted rather than fabricated.
        </div>
      )}

      <div className="playground-layout">
        {/* Left column: Input & Controls */}
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">01 / Input &amp; Pipeline Selection</h3>
            <button
              type="button"
              className="btn btn--sm"
              onClick={() => setText('')}
            >
              CLEAR
            </button>
          </div>

          <div style={{ marginBottom: 10 }}>
            <div className="panel-meta" style={{ marginBottom: 5 }}>
              EXAMPLE INPUTS
            </div>
            <div className="btn-group">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex.label}
                  type="button"
                  className={`btn btn--sm ${text === ex.text ? 'btn--active' : ''}`}
                  onClick={() => setText(ex.text)}
                >
                  [{ex.tag}] {ex.label}
                </button>
              ))}
            </div>
          </div>

          <label htmlFor="playground-input" className="panel-meta" style={{ display: 'block', marginBottom: 4 }}>
            HINDI / HINGLISH TEXT ({text.length} CHARS)
          </label>
          <textarea
            id="playground-input"
            className="input-textarea"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Enter Romanized Hinglish, Devanagari Hindi, or mixed text..."
          />

          <div style={{ marginTop: 12 }}>
            <div className="panel-meta" style={{ marginBottom: 5 }}>
              REPRESENTATION / TOKENIZER MODE
            </div>
            <div className="btn-group">
              {(['roman', 'devanagari', 'phonetic'] as PipelineId[]).map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`btn ${!compareAll && pipeline === p ? 'btn--active' : ''}`}
                  onClick={() => {
                    setCompareAll(false)
                    setPipeline(p)
                  }}
                >
                  {PIPELINE_META[p].name}
                </button>
              ))}
              <button
                type="button"
                className={`btn ${compareAll ? 'btn--ink' : ''}`}
                onClick={() => setCompareAll((v) => !v)}
              >
                {compareAll ? '✓ COMPARE ALL (3)' : 'COMPARE ALL (3)'}
              </button>
            </div>
            <p className="panel-meta" style={{ marginTop: 6, marginBottom: 0 }}>
              {compareAll
                ? 'Side-by-side comparison of Roman, Devanagari, and Phonetic pipelines.'
                : PIPELINE_META[pipeline].desc}
            </p>
          </div>

          {/* Word-by-word transformation breakdown */}
          <div style={{ marginTop: 14, paddingTop: 12, borderTop: '1px dashed var(--border-dashed)' }}>
            <div className="panel-header" style={{ borderBottom: 'none', marginBottom: 6, paddingBottom: 0 }}>
              <h4 className="panel-title">Word-Level Transformation Trace</h4>
              <span className="panel-meta">{wordBreakdown.length} words</span>
            </div>
            <div className="word-chip-grid">
              {wordBreakdown.map((w, idx) => (
                <div
                  key={`${w.original}-${idx}`}
                  className={`word-chip ${
                    w.status === 'mapped_hindi'
                      ? 'word-chip--mapped'
                      : w.status === 'direct_devanagari'
                      ? 'word-chip--direct'
                      : 'word-chip--unchanged'
                  }`}
                  title={`Category: ${w.category}${w.confidence ? ` (${w.confidence})` : ''}`}
                >
                  <span>
                    <strong>{w.original}</strong>
                  </span>
                  <span>
                    {w.status === 'mapped_hindi'
                      ? `-> ${w.devanagari} -> ${w.ipa}`
                      : w.status === 'direct_devanagari'
                      ? `-> ${w.ipa}`
                      : `[${w.category}] unchanged`}
                  </span>
                </div>
              ))}
              {wordBreakdown.length === 0 && (
                <span className="panel-meta">Enter text above to inspect word-level normalization and IPA conversion.</span>
              )}
            </div>
          </div>
        </div>

        {/* Right column: Live Output */}
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              02 / {compareAll ? 'Side-by-Side Pipeline Comparison' : `${PIPELINE_META[pipeline].name} Output`}
            </h3>
            <span className="panel-meta">{loading ? 'PROCESSING...' : 'READY'}</span>
          </div>

          {error && (
            <div className="notice notice--warn" style={{ marginBottom: 10 }}>
              {error}
            </div>
          )}

          {!compareAll && singleData && (
            <SinglePipelineOutput
              result={singleData.result}
              vocabQuery={vocabQuery}
              setVocabQuery={setVocabQuery}
              onVocabSearch={handleVocabSearch}
              vocabMatches={vocabMatches}
              vocabError={vocabError}
            />
          )}

          {compareAll && compareData && (
            <div>
              <div className="notice" style={{ marginBottom: 12 }}>
                <strong>Comparison note:</strong> Token count and representation length depend on each tokenizer&apos;s segmentation rules. Lower token count alone does not mean a tokenizer produces a better language model; see the <strong>RESULTS</strong> section for bits per original Roman character.
              </div>
              <div className="grid-3">
                {(['roman', 'devanagari', 'phonetic'] as PipelineId[]).map((p) => (
                  <CompareCard key={p} result={compareData.results[p]} />
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

function SinglePipelineOutput({
  result,
  vocabQuery,
  setVocabQuery,
  onVocabSearch,
  vocabMatches,
  vocabError,
}: {
  result: PipelineTokenizeResult
  vocabQuery: string
  setVocabQuery: (q: string) => void
  onVocabSearch: (e: React.FormEvent) => void
  vocabMatches: Array<{ token: string; id: number }> | null
  vocabError: string | null
}) {
  return (
    <div>
      <div className="stat-strip" style={{ marginBottom: 12 }}>
        <div className="stat-box">
          <div className="stat-label">Original Chars</div>
          <div className="stat-value">{result.original_char_count}</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Output Chars</div>
          <div className="stat-value">{result.represented_char_count}</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">BPE Token Count</div>
          <div className="stat-value">{result.token_count ?? 'N/A'}</div>
          <div className="stat-sub">
            {result.bpe_available ? `Vocab: ${result.vocab_size}` : 'Artifact missing'}
          </div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Chars / Token</div>
          <div className="stat-value">{result.chars_per_token ?? 'N/A'}</div>
        </div>
      </div>

      <div className="pipeline-trace">
        <div className="trace-stage">
          <div className="trace-stage-label">
            <span>Stage 1 · Original Input</span>
            <span>{result.original_char_count} chars</span>
          </div>
          <div className="trace-stage-text">{result.original_text || '(empty)'}</div>
        </div>

        {result.devanagari_text !== null && (
          <div className="trace-stage">
            <div className="trace-stage-label">
              <span>Stage 2 · Devanagari Normalization (5,345 Hindi mappings)</span>
              <span>{result.devanagari_text.length} chars</span>
            </div>
            <div className="trace-stage-text">{result.devanagari_text || '(empty)'}</div>
          </div>
        )}

        {result.ipa_text !== null && (
          <div className="trace-stage">
            <div className="trace-stage-label">
              <span>Stage 3 · Epitran IPA (hin-Deva on Devanagari spans)</span>
              <span>{result.ipa_text.length} chars</span>
            </div>
            <div className="trace-stage-text">{result.ipa_text || '(empty)'}</div>
          </div>
        )}

        <div className="trace-stage">
          <div className="trace-stage-label">
            <span>
              {result.pipeline === 'roman'
                ? 'Stage 2 · BPE Tokenization'
                : result.pipeline === 'devanagari'
                ? 'Stage 3 · BPE Tokenization'
                : 'Stage 4 · BPE Tokenization'}
            </span>
            <span>{result.bpe_available ? `${result.token_count} tokens` : 'Unavailable'}</span>
          </div>

          {result.bpe_available && result.tokens && result.token_ids ? (
            <div className="bpe-token-list">
              {result.tokens.map((tok, i) => (
                <span key={`${tok}-${i}`} className={`bpe-token bpe-token--${i % 4}`}>
                  <span>{tok}</span>
                  <span className="bpe-token-id">{result.token_ids?.[i]}</span>
                </span>
              ))}
            </div>
          ) : (
            <div className="panel-meta">{result.bpe_missing_reason}</div>
          )}
        </div>
      </div>

      {result.bpe_available && (
        <div style={{ marginTop: 12, paddingTop: 10, borderTop: '1px dashed var(--border-dashed)' }}>
          <form onSubmit={onVocabSearch} style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <label htmlFor="vocab-query" className="panel-meta">
              VOCABULARY LOOKUP:
            </label>
            <input
              id="vocab-query"
              type="text"
              className="text-input"
              value={vocabQuery}
              onChange={(e) => setVocabQuery(e.target.value)}
              placeholder="Substring in tokenizer vocab..."
            />
            <button type="submit" className="btn btn--sm">
              SEARCH VOCAB
            </button>
          </form>
          {vocabError && <p className="panel-meta" style={{ color: 'var(--rust)' }}>{vocabError}</p>}
          {vocabMatches && (
            <div className="bpe-token-list" style={{ marginTop: 8 }}>
              {vocabMatches.length === 0 ? (
                <span className="panel-meta">No vocabulary entries matched.</span>
              ) : (
                vocabMatches.map((m) => (
                  <span key={m.id} className="bpe-token bpe-token--0">
                    <span>{m.token}</span>
                    <span className="bpe-token-id">{m.id}</span>
                  </span>
                ))
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function CompareCard({ result }: { result: PipelineTokenizeResult }) {
  return (
    <div className="panel panel--dashed" style={{ padding: 10 }}>
      <div className="panel-header" style={{ marginBottom: 8 }}>
        <h4 className="panel-title">{PIPELINE_META[result.pipeline].name}</h4>
        <span className="panel-meta">{result.represented_char_count} chars</span>
      </div>
      <div className="trace-stage" style={{ marginBottom: 8 }}>
        <div className="trace-stage-label">
          <span>Representation</span>
        </div>
        <div className="trace-stage-text" style={{ fontSize: 12 }}>
          {result.represented_text || '(empty)'}
        </div>
      </div>
      <div className="panel-meta" style={{ marginBottom: 4 }}>
        Tokens: {result.token_count ?? 'N/A (BPE JSON missing)'}
      </div>
      {result.bpe_available && result.tokens ? (
        <div className="bpe-token-list">
          {result.tokens.map((tok, i) => (
            <span key={`${tok}-${i}`} className={`bpe-token bpe-token--${i % 4}`}>
              <span>{tok}</span>
              <span className="bpe-token-id">{result.token_ids?.[i]}</span>
            </span>
          ))}
        </div>
      ) : (
        <div className="panel-meta" style={{ fontSize: 11 }}>
          Requires trained <code>tokenizer_{result.pipeline}_100k_final_epitran.json</code>.
        </div>
      )}
    </div>
  )
}

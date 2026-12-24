import { useEffect, useMemo, useState } from 'react'
import type { NormalizationData } from '../types/research'

const PAGE_SIZE = 50

export function NormalizationSection() {
  const [data, setData] = useState<NormalizationData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState<string>('ALL')
  const [page, setPage] = useState(0)

  useEffect(() => {
    fetch('/data/normalization_data.json')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : 'Failed to load normalization data'))
  }, [])

  const categories = useMemo(() => {
    if (!data) return ['ALL']
    return ['ALL', ...Object.keys(data.stats.category_type_counts)]
  }, [data])

  const filteredRows = useMemo(() => {
    if (!data) return []
    const q = query.trim().toLowerCase()
    return data.rows.filter((row) => {
      if (category !== 'ALL' && row.t !== category) return false
      if (!q) return true
      return (
        row.w.toLowerCase().includes(q) ||
        row.d.toLowerCase().includes(q) ||
        row.n.toLowerCase().includes(q)
      )
    })
  }, [data, query, category])

  useEffect(() => {
    setPage(0)
  }, [query, category])

  if (error) {
    return <div className="notice notice--warn">Failed to load normalization table: {error}</div>
  }
  if (!data) {
    return <div className="panel">Loading 12,679 normalization entries...</div>
  }

  const s = data.stats
  const totalPages = Math.max(1, Math.ceil(filteredRows.length / PAGE_SIZE))
  const pageRows = filteredRows.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE)

  // Real examples from the actual dataset
  const exampleWords = ['hai', 'nhi', 'the', 'unfollowed', 'bjp', 'waqt']
  const realExamples = exampleWords
    .map((w) => data.rows.find((r) => r.w === w))
    .filter((r): r is NonNullable<typeof r> => Boolean(r))

  return (
    <section aria-label="Normalization Explorer">
      <div className="section-header">
        <div>
          <div className="section-kicker">SECTION 04 · SCRIPT NORMALIZATION INVENTORY</div>
          <h2 className="section-heading">Devanagari Normalization Explorer (results/normalization_95pct.csv)</h2>
        </div>
        <div className="section-note">
          {s.selected_word_types.toLocaleString()} selected word types · {s.hindi_mapped_types.toLocaleString()} mapped to Devanagari
        </div>
      </div>

      {/* Explicit Type vs Occurrence Statistics */}
      <div className="stat-strip" style={{ marginBottom: 14 }}>
        <div className="stat-box">
          <div className="stat-label">Corpus Word Types</div>
          <div className="stat-value">{s.corpus_unique_word_types.toLocaleString()}</div>
          <div className="stat-sub">Unique types in 100K inventory</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Selected Word Types</div>
          <div className="stat-value">{s.selected_word_types.toLocaleString()}</div>
          <div className="stat-sub">Targeted ~95% corpus occurrences</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Hindi Mappings Applied</div>
          <div className="stat-value">{s.hindi_mapped_types.toLocaleString()}</div>
          <div className="stat-sub">Only word_type=HINDI converted</div>
        </div>
        <div className="stat-box">
          <div className="stat-label">Selected Occurrences</div>
          <div className="stat-value">{s.selected_total_occurrences.toLocaleString()}</div>
          <div className="stat-sub">
            Hindi: {s.hindi_mapped_occurrences.toLocaleString()} ({s.hindi_occurrence_share_of_selected_pct}%)
          </div>
        </div>
      </div>

      <div className="notice notice--neutral" style={{ marginBottom: 14 }}>
        <strong>Coverage clarification:</strong> &ldquo;95% normalization&rdquo; refers to selecting the most frequent <code>12,679</code> word types (out of <code>56,170</code>) to cover ~95% of corpus word occurrences for LLM-assisted classification. It does <strong>not</strong> mean 95% of characters were converted or that 95% linguistic accuracy was independently verified. Only rows labeled <code>HINDI</code> (<code>5,345</code> types) were mapped to Devanagari; <code>ENGLISH</code>, <code>PROPER_NOUN</code>, <code>MIXED</code>, <code>UNCERTAIN</code>, <code>ABBREVIATION</code>, and <code>NUMBER</code> rows remained unchanged.
      </div>

      {/* Category breakdown + Real Examples */}
      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Model-Returned Category Breakdown</h3>
            <span className="panel-meta">GPT-4.1-MINI OUTPUTS</span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Category</th>
                  <th className="num">Word Types</th>
                  <th className="num">Occurrences</th>
                  <th>Action in Pipeline</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(s.category_type_counts).map(([cat, count]) => (
                  <tr key={cat}>
                    <td className="mono">{cat}</td>
                    <td className="num">{count.toLocaleString()}</td>
                    <td className="num">{(s.category_occurrence_counts[cat] ?? 0).toLocaleString()}</td>
                    <td>{cat === 'HINDI' ? 'Mapped to Devanagari' : 'Left unchanged'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Real Examples from Normalization Inventory</h3>
            <span className="panel-meta">VERIFIED ROWS</span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Word</th>
                  <th>Category</th>
                  <th>Devanagari / Form</th>
                  <th className="num">Freq</th>
                </tr>
              </thead>
              <tbody>
                {realExamples.map((r) => (
                  <tr key={r.w}>
                    <td className="mono"><strong>{r.w}</strong></td>
                    <td className="mono">{r.t}</td>
                    <td className="mono">{r.m ? `${r.d} (mapped)` : `${r.d} (unchanged)`}</td>
                    <td className="num">{r.f.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Searchable Table */}
      <div className="panel">
        <div className="panel-header" style={{ flexWrap: 'wrap' }}>
          <h3 className="panel-title">Searchable Word Mapping Table</h3>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <input
              type="text"
              className="text-input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search Roman word, Devanagari, or notes..."
              style={{ minWidth: 260 }}
            />
            <span className="panel-meta">
              Showing {filteredRows.length.toLocaleString()} matching rows
            </span>
          </div>
        </div>

        <div className="btn-group" style={{ marginBottom: 10 }}>
          {categories.map((cat) => (
            <button
              key={cat}
              type="button"
              className={`btn btn--sm ${category === cat ? 'btn--active' : ''}`}
              onClick={() => setCategory(cat)}
            >
              {cat}
              {cat !== 'ALL' ? ` (${s.category_type_counts[cat]?.toLocaleString()})` : ''}
            </button>
          ))}
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Word</th>
                <th>Category</th>
                <th>Canonical Form</th>
                <th>Status</th>
                <th>Confidence</th>
                <th className="num">Frequency</th>
                <th>Notes</th>
              </tr>
            </thead>
            <tbody>
              {pageRows.map((r) => (
                <tr key={r.w}>
                  <td className="mono"><strong>{r.w}</strong></td>
                  <td className="mono">{r.t}</td>
                  <td className="mono">{r.d}</td>
                  <td>
                    <span className={`pixel-badge ${r.m ? 'pixel-badge--olive' : ''}`}>
                      {r.m ? 'MAPPED' : 'UNCHANGED'}
                    </span>
                  </td>
                  <td className="mono">{r.c}</td>
                  <td className="num">{r.f.toLocaleString()}</td>
                  <td style={{ maxWidth: 360, fontSize: 11.5, color: 'var(--ink-muted)' }}>{r.n}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 10 }}>
          <span className="panel-meta">
            Page {page + 1} of {totalPages}
          </span>
          <div className="btn-group">
            <button
              type="button"
              className="btn btn--sm"
              disabled={page === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
            >
              PREV
            </button>
            <button
              type="button"
              className="btn btn--sm"
              disabled={page + 1 >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            >
              NEXT
            </button>
          </div>
        </div>
      </div>
    </section>
  )
}

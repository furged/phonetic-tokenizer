export function AboutSection() {
  return (
    <section aria-label="About the Research">
      <div className="section-header">
        <div>
          <div className="section-kicker">SECTION 05 · RESEARCH OVERVIEW &amp; SCOPE</div>
          <h2 className="section-heading">Sound Over Spelling: Overview, Limitations &amp; References</h2>
        </div>
        <div className="section-note">Final four-seed Epitran experiment · December 2026</div>
      </div>

      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Research Question</h3>
            <span className="panel-meta">MOTIVATION</span>
          </div>
          <p style={{ marginTop: 0 }}>
            Romanized Hindi/Hinglish lacks a single standardized orthography: the same Hindi word frequently appears under multiple Roman spellings (e.g., <code>acha</code>, <code>accha</code>, <code>achha</code>, <code>achcha</code> for अच्छा; <code>kuch</code>, <code>kuchh</code> for कुछ). Spelling-based subword tokenizers split these pronunciation-equivalent variants into distinct token sequences.
          </p>
          <p style={{ marginBottom: 0 }}>
            This study investigates whether transforming Hindi portions of Hinglish text into Devanagari or into Epitran-generated IPA strings prior to Byte Pair Encoding (BPE) changes the prediction cost of a matched small decoder-only Transformer trained from scratch.
          </p>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">Abstract</h3>
            <span className="panel-meta">SUMMARY OF FINDINGS</span>
          </div>
          <p style={{ marginTop: 0 }}>
            We evaluate three matched 2,000-vocabulary BPE pipelines (<strong>Roman BPE</strong>, <strong>Devanagari BPE</strong>, and <strong>Phonetic BPE</strong>, which applies Devanagari normalization followed by Epitran 1.36.0 <code>hin-Deva</code>) on an aligned 100,000-line sample of L3Cube-HingCorpus (90,000 train / 10,000 test; 999,457 original Roman test characters) across four random seeds (42, 17, 23, 101) using a 1.34M-parameter nanoGPT-style Transformer.
          </p>
          <p style={{ marginBottom: 0 }}>
            On the shared-denominator metric (bits per original Roman character), Phonetic BPE achieved the lowest four-seed mean (<code>2.150938 ± 0.001698</code>), followed closely by Devanagari BPE (<code>2.154471 ± 0.001658</code>) and Roman BPE (<code>2.254790 ± 0.000763</code>). The difference between Phonetic and Devanagari BPE is small (~0.164%) and reflects the complete preprocessing pipeline rather than isolated phonetic conversion.
          </p>
        </div>
      </div>

      <div className="grid-2" style={{ marginBottom: 14 }}>
        <div className="panel panel--muted">
          <div className="panel-header">
            <h3 className="panel-title">Limitations &amp; Scope</h3>
            <span className="panel-meta">TRANSPARENCY</span>
          </div>
          <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <li>The experiment uses one 100,000-line sampled corpus from L3Cube-HingCorpus.</li>
            <li>The language model is relatively small (~1.34M parameters, 4 layers, 5 epochs); results should not be generalized automatically to larger models or other domains.</li>
            <li>All four random seeds share the same 10,000-line held-out test set and are too few for strong statistical-significance claims.</li>
            <li>Epitran IPA conversion has not been independently validated through a stratified manual phonetic audit and may contain transliteration errors.</li>
            <li>Unmapped, English, proper-noun, mixed, uncertain, abbreviation, and number tokens remain unchanged.</li>
            <li>Downstream sentiment classification, spelling-perturbation robustness, and harmful lexical-collision evaluations were not completed in this final experiment.</li>
          </ul>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h3 className="panel-title">References &amp; Tools</h3>
            <span className="panel-meta">DOCUMENTED IN REPO</span>
          </div>
          <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 7 }}>
            <li>
              <strong>Dataset:</strong> L3Cube-HingCorpus (Romanized Hinglish archive).
            </li>
            <li>
              <strong>Context-assisted normalization:</strong> GPT-4.1-mini for classification and canonical Devanagari mapping of selected word types.
            </li>
            <li>
              <strong>Phonetic conversion:</strong>{' '}
              <a href="https://github.com/dmort27/epitran" target="_blank" rel="noreferrer">
                Epitran
              </a>{' '}
              (version 1.36.0, <code>hin-Deva</code>).
            </li>
            <li>
              <strong>Tokenizer:</strong>{' '}
              <a href="https://github.com/huggingface/tokenizers" target="_blank" rel="noreferrer">
                Hugging Face Tokenizers
              </a>{' '}
              (BPE, target vocab 2,000).
            </li>
            <li>
              <strong>Model:</strong> Custom nanoGPT-style decoder-only Transformer (<code>model/nanogpt.py</code>).
            </li>
            <li>
              <strong>Literature precedent:</strong> Goriely et al. (2024), GPT-2-style from-scratch phoneme-vs-orthography comparison (cited in <code>results/model_identification.md</code>).
            </li>
          </ul>
        </div>
      </div>

      <div className="panel" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <strong>Source Repository:</strong>{' '}
          <span className="panel-meta">Scripts, experimental logs, metrics CSVs, and normalization inventory</span>
        </div>
        <a
          href="https://github.com/furged/phonetic-tokenizer"
          target="_blank"
          rel="noreferrer"
          className="btn btn--ink"
          style={{ textDecoration: 'none' }}
        >
          github.com/furged/phonetic-tokenizer ↗
        </a>
      </div>
    </section>
  )
}

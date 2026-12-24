import { useEffect, useState } from 'react'
import { apiUrl } from './config/api'
import type { HealthResponse, NavSection } from './types/research'
import { Masthead } from './components/Masthead'
import { PlaygroundSection } from './components/PlaygroundSection'
import { ResultsSection } from './components/ResultsSection'
import { MethodSection } from './components/MethodSection'
import { NormalizationSection } from './components/NormalizationSection'
import { AboutSection } from './components/AboutSection'

export function App() {
  const [active, setActive] = useState<NavSection>('PLAYGROUND')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [backendError, setBackendError] = useState<string | null>(null)

  useEffect(() => {
    fetch(apiUrl('/api/health'))
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then((data: HealthResponse) => {
        setHealth(data)
        setBackendError(null)
      })
      .catch((err) => {
        setBackendError(err instanceof Error ? err.message : 'Backend unavailable')
      })
  }, [])

  return (
    <div className="site-shell">
      <Masthead
        active={active}
        onSelect={setActive}
        backendOnline={health ? true : backendError ? false : null}
      />

      <main className="main-content">
        {active === 'PLAYGROUND' && (
          <PlaygroundSection health={health} backendError={backendError} />
        )}
        {active === 'RESULTS' && <ResultsSection />}
        {active === 'METHOD' && <MethodSection />}
        {active === 'NORMALIZATION' && <NormalizationSection />}
        {active === 'ABOUT' && <AboutSection />}
      </main>

      <footer className="site-footer">
        <span>SOUND OVER SPELLING · HINGLISH PHONETIC TOKENIZATION STUDY</span>
        <span>
          REPO:{' '}
          <a href="https://github.com/furged/phonetic-tokenizer" target="_blank" rel="noreferrer">
            https://github.com/furged/phonetic-tokenizer
          </a>
        </span>
      </footer>
    </div>
  )
}

export default App

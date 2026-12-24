import type { ReactNode } from 'react'
import type { NavSection } from '../types/research'
import {
  PixelChartIcon,
  PixelDocIcon,
  PixelFlowIcon,
  PixelTableIcon,
  PixelTerminalIcon,
} from './PixelIcons'

interface MastheadProps {
  active: NavSection
  onSelect: (section: NavSection) => void
  backendOnline: boolean | null
}

const NAV_ITEMS: Array<{ id: NavSection; num: string; label: string; icon: ReactNode }> = [
  { id: 'PLAYGROUND', num: '01', label: 'PLAYGROUND', icon: <PixelTerminalIcon /> },
  { id: 'RESULTS', num: '02', label: 'RESULTS', icon: <PixelChartIcon /> },
  { id: 'METHOD', num: '03', label: 'METHOD', icon: <PixelFlowIcon /> },
  { id: 'NORMALIZATION', num: '04', label: 'NORMALIZATION', icon: <PixelTableIcon /> },
  { id: 'ABOUT', num: '05', label: 'ABOUT', icon: <PixelDocIcon /> },
]

export function Masthead({ active, onSelect, backendOnline }: MastheadProps) {
  return (
    <header className="masthead">
      <div className="masthead-meta-strip">
        <div className="masthead-meta-group">
          <span className="pixel-badge pixel-badge--olive">VOL. 01 / 2026</span>
          <span>RESEARCH PROJECT</span>
          <span>ISSUE NO. 04 · EPITRAN-1.36.0</span>
        </div>
        <div className="masthead-meta-group">
          <span>L3CUBE-HINGCORPUS · 100K LINES · 4 SEEDS</span>
          <span
            className={`pixel-badge ${
              backendOnline === true ? 'pixel-badge--olive' : backendOnline === false ? 'pixel-badge--rust' : ''
            }`}
          >
            {backendOnline === true
              ? 'API: LIVE'
              : backendOnline === false
              ? 'API: OFFLINE'
              : 'API: CHECKING'}
          </span>
        </div>
      </div>

      <div className="masthead-title-row">
        <div>
          <h1 className="masthead-title">SOUND OVER SPELLING</h1>
          <p className="masthead-subtitle">
            A Comparative Study of Phonetic vs. Subword Tokenization for Hindi/Hinglish Language Modeling
          </p>
        </div>

        <nav className="masthead-nav" aria-label="Primary sections">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelect(item.id)}
              className={`nav-tab ${active === item.id ? 'nav-tab--active' : ''}`}
              aria-current={active === item.id ? 'page' : undefined}
            >
              <span className="nav-tab-num">{item.num}</span>
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
      </div>
    </header>
  )
}

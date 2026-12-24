export type PipelineId = 'roman' | 'devanagari' | 'phonetic'

export type NavSection = 'PLAYGROUND' | 'RESULTS' | 'METHOD' | 'NORMALIZATION' | 'ABOUT'

export interface HealthResponse {
  status: string
  hindi_mappings_loaded: number
  inventory_entries_loaded: number
  epitran_lang: string
  bpe_tokenizers_loaded: Record<PipelineId, boolean>
  missing_tokenizer_paths: Record<PipelineId, string>
}

export interface WordBreakdownItem {
  original: string
  devanagari: string
  ipa: string
  status: 'mapped_hindi' | 'direct_devanagari' | 'unchanged'
  category: string
  confidence: string | null
}

export interface PipelineTokenizeResult {
  pipeline: PipelineId
  original_text: string
  devanagari_text: string | null
  ipa_text: string | null
  represented_text: string
  original_char_count: number
  represented_char_count: number
  bpe_available: boolean
  bpe_missing_reason: string | null
  tokens: string[] | null
  token_ids: number[] | null
  token_count: number | null
  vocab_size: number | null
  chars_per_token: number | null
}

export interface TokenizeSingleResponse {
  mode: 'single'
  word_breakdown: WordBreakdownItem[]
  result: PipelineTokenizeResult
}

export interface TokenizeCompareResponse {
  mode: 'compare_all'
  word_breakdown: WordBreakdownItem[]
  results: Record<PipelineId, PipelineTokenizeResult>
}

export interface VocabLookupResponse {
  pipeline: PipelineId
  query: string
  matches: Array<{ token: string; id: number }>
}

export interface ExperimentConfig {
  dataset: string
  sample_lines: number
  train_lines: number
  test_lines: number
  vocab_size: number
  max_seq_length: number
  n_layers: number
  n_heads: number
  n_embed: number
  dropout: number
  batch_size: number
  learning_rate: number
  epochs: number
  original_roman_test_characters: number
  trainable_parameters: number
  seeds: number[]
}

export interface SummaryRow {
  pipeline: PipelineId
  bits_per_token_mean: number
  bits_per_token_std: number
  bits_per_original_char_mean: number
  bits_per_original_char_std: number
  test_tokens_scored: number
}

export interface PerSeedRow {
  seed: number
  run_tag: string
  pipeline: PipelineId
  bits_per_token: number
  bits_per_original_char: number
  test_tokens_scored: number
  test_cross_entropy_nats: number
  original_roman_test_characters: number
}

export interface PairedRow {
  seed: number
  run_tag: string
  devanagari_bpc: number
  phonetic_bpc: number
  difference: number
  relative_reduction_pct: number
}

export interface EpochMetricRow {
  seed: number
  run_tag: string
  pipeline: PipelineId
  epoch: number
  train_loss: number
  bits_per_token: number | null
  bits_per_original_char: number | null
}

export interface CurvePoint {
  step: number
  loss: number
}

export interface VerifiedResultsData {
  experiment_config: ExperimentConfig
  summary: SummaryRow[]
  per_seed: PerSeedRow[]
  paired: PairedRow[]
  epoch_metrics: EpochMetricRow[]
  training_curves: Record<string, Record<PipelineId, CurvePoint[]>>
}

export interface NormalizationRow {
  w: string
  f: number
  of: string
  t: string
  d: string
  c: string
  n: string
  m: boolean
}

export interface NormalizationStats {
  corpus_unique_word_types: number
  selected_word_types: number
  hindi_mapped_types: number
  selected_total_occurrences: number
  hindi_mapped_occurrences: number
  hindi_occurrence_share_of_selected_pct: number
  category_type_counts: Record<string, number>
  category_occurrence_counts: Record<string, number>
  confidence_counts: Record<string, number>
}

export interface NormalizationData {
  stats: NormalizationStats
  rows: NormalizationRow[]
}

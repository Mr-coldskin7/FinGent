/**
 * Converts the team contract v1.0 `replay.json` (snake_case, exported by the alert backend)
 * into the page's own replay model. Validation of the result stays in parseReplay().
 */
import type { Level, ReplayData, Status } from './model'

type Source = ReplayData['events'][number]

interface Evidence {
  id: string
  title?: string
  source_type?: string
  url?: string | null
  published_at?: string | null
  excerpt?: string
}
interface ContractAlert {
  alert_id: string
  event_id: string
  title: string
  risk_level: Level
  created_at: string
  impact_analysis: string
  affected_holdings: {
    portfolio_id: string
    portfolio_name?: string
    symbol: string
    relation: 'direct' | 'indirect'
    transmission_path?: string[]
  }[]
  action_recommendations: string[]
  human_confirm_items: { text: string }[]
  evidence: Evidence[]
  agent_votes?: {
    agent: string
    agent_label?: string
    vote: string
    summary?: string
    evidence_ids?: string[]
    degraded?: boolean
  }[]
  consultation_steps?: {
    timestamp: string
    agent: string
    agent_label?: string
    step_type: string
    title: string
    tool_name?: string | null
    detail?: string
    evidence_ids?: string[]
  }[]
  status: string
}
export interface ContractReplay {
  schema_version: string
  meta: {
    story_title: string
    is_historical_replay: boolean
    exported_at?: string
    disclaimer?: string
    video_url?: string | null
  }
  portfolios: { portfolio_id: string; name?: string }[]
  relations?: {
    source_id: string
    source_label?: string
    target_id: string
    target_label?: string
    relation_label?: string
    evidence_source?: string
    source_url?: string | null
  }[]
  events: {
    event_id: string
    event_type: string
    symbol: string | null
    title?: string
    summary?: string
    occurred_at: string
    detected_at: string
    source_name?: string
    source_url?: string | null
    raw_data: Record<string, unknown>
  }[]
  alerts: ContractAlert[]
  push_logs?: {
    alert_id: string
    channel: string
    sent_at: string
    status?: string
    title: string
    preview_lines?: string[]
  }[]
  evaluation?: {
    positive_samples: number
    negative_samples: number
    metrics: { false_positive_rate: number; false_negative_rate: number }
    error_cases?: {
      case_id: string
      type: string
      symbol?: string
      date?: string
      what_happened?: string
      root_cause?: string
      candidate_rule?: string
    }[]
  } | null
}

const REPO = 'https://github.com/Mr-coldskin7/FinGent'
const votes: Record<string, string> = { BUY: '买入', SELL: '卖出', HOLD: '观望', REDUCE: '减仓', STRONG_BUY: '强烈买入', STRONG_SELL: '强烈卖出' }
const channels: Record<string, string> = { feishu: '飞书', wecom: '企业微信' }
const pushStatus: Record<string, string> = { sent: '已发送', failed: '发送失败' }
const statuses: Record<string, Status> = {
  pending: 'PENDING',
  confirmed: 'CONFIRMED',
  ignored: 'IGNORED',
}

export function isContract(input: unknown): input is ContractReplay {
  return typeof input === 'object' && input !== null && 'schema_version' in input
}

const https = (url?: string | null) => (url && /^https:\/\//.test(url) ? url : null)
const byTime = <T>(rows: T[], at: (row: T) => string) =>
  [...rows].sort((a, b) => Date.parse(at(a)) - Date.parse(at(b)))

/** Recover a count from its published rate; refuse rates that no whole count can produce. */
function count(rate: number, total: number, field: string) {
  const n = Math.round(rate * total)
  if (!(n >= 0 && n <= total) || Math.abs((total ? n / total : 0) - rate) > 0.0051)
    throw Error('请检查回放字段 evaluation.metrics.' + field + '（与样本数对不上）')
  return n
}

export function fromContract(d: ContractReplay): ReplayData {
  if (d.schema_version !== '1.0') throw Error('请检查回放字段 schema_version（仅支持 1.0）')

  const events = byTime(d.events, (e) => e.detected_at).map((e) => ({
    id: e.event_id,
    type: e.event_type,
    symbol: e.symbol || '宏观',
    title: e.title || e.summary || e.event_id,
    occurred_at: e.occurred_at,
    detected_at: e.detected_at,
    source: e.source_name || '来源见链接',
    source_url: https(e.source_url),
    raw_data: { ...(e.summary ? { 摘要: e.summary } : {}), ...e.raw_data },
  }))
  const sources = new Map<string, Source>()
  const taken = new Map<string, string>(events.map((e) => [e.id, '']))

  /** Evidence ids are only unique inside one alert, so a clash gets a numbered id. */
  function addSource(e: Evidence, at: string) {
    const body = JSON.stringify(e)
    let id = e.id
    for (let n = 2; taken.has(id) && taken.get(id) !== body; n++) id = e.id + '-' + n
    taken.set(id, body)
    sources.set(id, {
      id,
      type: e.source_type || 'evidence',
      symbol: '',
      title: e.title || e.id,
      occurred_at: e.published_at || '',
      detected_at: at,
      source: e.source_type || '证据',
      source_url: https(e.url),
      raw_data: { 摘录: e.excerpt || '未提供摘录' },
    })
    return id
  }

  const label = new Map<string, string>()
  for (const r of d.relations ?? []) {
    if (r.source_label) label.set(r.source_id, r.source_label)
    if (r.target_label) label.set(r.target_id, r.target_label)
  }
  for (const p of d.portfolios) if (p.name) label.set(p.portfolio_id, p.name)

  const steps: ReplayData['steps'] = []
  const paths = new Map<string, NonNullable<ReplayData['paths']>[number]>()
  const alerts = byTime(d.alerts, (a) => a.created_at).map((a) => {
    const ids = new Map(a.evidence.map((e) => [e.id, addSource(e, a.created_at)]))
    // An id missing from the alert's evidence is kept, so validation reports it.
    const refs = (list?: string[]) => (list ?? []).map((id) => ids.get(id) ?? id)
    const log = a.consultation_steps ?? []
    for (const s of log)
      steps.push({
        at: s.timestamp,
        agent: s.agent_label || s.agent,
        tool: s.title,
        opinion: s.detail || s.title,
        vote: '',
        evidence: refs(s.evidence_ids),
        alert_id: a.alert_id,
      })
    const votedAt = log.find((s) => s.step_type === 'vote_summary')?.timestamp ?? a.created_at
    for (const v of a.agent_votes ?? [])
      steps.push({
        at: votedAt,
        agent: v.agent_label || v.agent,
        tool: '投票',
        opinion: v.summary || '未提供理由',
        vote: v.degraded ? '未完成' : (votes[v.vote] ?? v.vote),
        evidence: refs(v.evidence_ids),
        alert_id: a.alert_id,
      })
    for (const h of a.affected_holdings) {
      const nodes = h.transmission_path ?? []
      const key = a.alert_id + '|' + nodes.join('>')
      if (nodes.length < 2 || paths.has(key)) continue
      const edges = (d.relations ?? []).filter(
        (r) =>
          r.evidence_source &&
          nodes.some((n, i) => {
            const next = nodes[i + 1]
            return (
              (n === r.source_id && next === r.target_id) || (n === r.target_id && next === r.source_id)
            )
          }),
      )
      paths.set(key, {
        alert_id: a.alert_id,
        nodes: nodes.map((n) => label.get(n) ?? n),
        evidence: [
          a.event_id,
          ...edges.map((r) =>
            addSource(
              {
                id: r.source_id + '-' + r.target_id,
                title: r.relation_label || '关联关系',
                source_type: '关系图谱',
                url: r.source_url,
                excerpt: r.evidence_source,
              },
              a.created_at,
            ),
          ),
        ],
      })
    }
    return {
      id: a.alert_id,
      event_id: a.event_id,
      at: a.created_at,
      title: a.title,
      risk_level: a.risk_level,
      impact_analysis: a.impact_analysis,
      affected_holdings: a.affected_holdings.map((h) => ({
        portfolio_id: h.portfolio_id,
        name: h.portfolio_name || label.get(h.portfolio_id),
        symbol: h.symbol,
        kind: h.relation,
      })),
      action_recommendations: a.action_recommendations,
      human_confirm_items: a.human_confirm_items.map((i) => i.text),
      evidence: [...new Set(ids.values())],
      status: statuses[a.status] ?? (a.status as Status),
    }
  })

  const e = d.evaluation
  const fp = e ? count(e.metrics.false_positive_rate, e.negative_samples, 'false_positive_rate') : 0
  const fn = e ? count(e.metrics.false_negative_rate, e.positive_samples, 'false_negative_rate') : 0
  return {
    version: 1,
    mode: d.meta.is_historical_replay ? 'historical' : 'sample',
    title: d.meta.story_title,
    run_id: 'REPLAY-' + (d.meta.exported_at ?? events[0]?.detected_at ?? '').slice(0, 10),
    disclaimer: d.meta.disclaimer,
    total_portfolios: d.portfolios.length,
    github_url: REPO,
    video_url: https(d.meta.video_url),
    events,
    sources: [...sources.values()],
    alerts,
    steps: byTime(steps, (s) => s.at),
    pushes: byTime(d.push_logs ?? [], (p) => p.sent_at).map((p) => ({
      at: p.sent_at,
      alert_id: p.alert_id,
      channel: channels[p.channel] ?? p.channel,
      recipient: pushStatus[p.status ?? ''] ?? p.status ?? '状态未记录',
      message: [p.title, ...(p.preview_lines ?? [])].join('\n'),
    })),
    paths: [...paths.values()],
    evaluation: e
      ? {
          tp: e.positive_samples - fn,
          fp,
          fn,
          tn: e.negative_samples - fp,
          errors: (e.error_cases ?? []).map((c) => ({
            kind: c.type === 'false_negative' ? ('FN' as const) : ('FP' as const),
            id: [c.symbol, c.date].filter(Boolean).join(' ') || c.case_id,
            reason: [c.what_happened, c.root_cause].filter(Boolean).join('。原因：') || '未说明',
          })),
          candidate: (e.error_cases ?? [])
            .map((c) => c.candidate_rule)
            .filter(Boolean)
            .join('；'),
        }
      : null,
  }
}

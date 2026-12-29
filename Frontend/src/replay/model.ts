import sample from './sample.json'
import { fromContract, isContract } from './contract'
export type Level = 'HIGH' | 'MEDIUM' | 'LOW'
export type Status = 'PENDING' | 'CONFIRMED' | 'IGNORED'
export interface Risk {
  id: string
  event_id: string
  at: string
  title: string
  risk_level: Level
  impact_analysis: string
  affected_holdings: {
    portfolio_id: string
    name?: string
    symbol: string
    kind: 'direct' | 'indirect'
  }[]
  action_recommendations: string[]
  human_confirm_items: string[]
  evidence: string[]
  status: Status
}
export interface ReplayData {
  version: 1
  title: string
  run_id: string
  total_portfolios: number
  steps: {
    at: string
    agent: string
    tool: string
    opinion: string
    vote: string
    evidence: string[]
    alert_id: string
  }[]
  pushes: { at: string; alert_id: string; channel: string; recipient: string; message: string }[]
  mode: 'sample' | 'historical'
  events: {
    id: string
    type: string
    symbol: string
    title: string
    occurred_at: string
    detected_at: string
    source: string
    source_url: string | null
    raw_data: Record<string, unknown>
  }[]
  /** Cited documents that are not events; occurred_at is the publication date, if known. */
  sources?: ReplayData['events']
  disclaimer?: string
  alerts: Risk[]
  github_url: string | null
  video_url: string | null
  evaluation: {
    tp: number
    fp: number
    tn: number
    fn: number
    errors: { kind: 'FP' | 'FN'; id: string; reason: string }[]
    candidate: string
  } | null
  paths?: { alert_id: string; nodes: string[]; evidence: string[] }[]
}
export const labels = {
  HIGH: '高风险',
  MEDIUM: '中风险',
  LOW: '低风险',
  PENDING: '待确认',
  CONFIRMED: '已确认',
  IGNORED: '已忽略',
}
export function clock(iso: string | number) {
  return new Date(new Date(iso).getTime() + 8 * 3600000).toISOString().slice(11, 19)
}
const urlOK = (v: unknown) =>
  v === null || (typeof v === 'string' && URL.canParse(v) && new URL(v).protocol === 'https:')
const strings = (a: unknown): a is string[] =>
  Array.isArray(a) && a.every((v) => typeof v === 'string' && v.trim())
function check(ok: unknown, field: string): asserts ok {
  if (!ok) throw Error('请检查回放字段 ' + field)
}
function ordered(values: string[], key: string) {
  let last = -Infinity
  for (const s of values) {
    const time = Date.parse(s)
    check(/T.+(Z|[+-]\d\d:\d\d)$/.test(s) && time >= last, key + ' 的时间格式或排序')
    last = time
  }
}
export function parseReplay(input: unknown): ReplayData {
  let d = input as ReplayData
  if (isContract(input)) {
    try {
      d = fromContract(input)
    } catch (e) {
      if (e instanceof Error && e.message.startsWith('请检查')) throw e
      throw Error('请检查回放字段是否齐全（契约 v1.0）')
    }
  }
  check(d?.version === 1 && ['sample', 'historical'].includes(d.mode), 'version / mode')
  check(
    strings([d.title, d.run_id]) && Number.isInteger(d.total_portfolios) && d.total_portfolios > 0,
    'title / run_id / total_portfolios',
  )
  check(urlOK(d.github_url) && urlOK(d.video_url), 'github_url / video_url（HTTPS 或 null）')
  check(
    Array.isArray(d.events) &&
      d.events.length &&
      Array.isArray(d.alerts) &&
      d.alerts.length &&
      Array.isArray(d.steps) &&
      Array.isArray(d.pushes),
    'events / alerts / steps / pushes',
  )
  ordered(
    d.events.map((e) => e.detected_at),
    'events',
  )
  ordered(
    d.alerts.map((a) => a.at),
    'alerts',
  )
  ordered(
    d.steps.map((s) => s.at),
    'steps',
  )
  ordered(
    d.pushes.map((p) => p.at),
    'pushes',
  )
  const events = new Map(d.events.map((e) => [e.id, e]))
  const risks = new Set(d.alerts.map((a) => a.id))
  check(events.size === d.events.length && risks.size === d.alerts.length, '重复的事件或预警 ID')
  for (const e of d.events) {
    ordered([e.occurred_at, e.detected_at], e.id)
    check(
      strings([e.id, e.type, e.title, e.symbol, e.source]) &&
        urlOK(e.source_url) &&
        e.raw_data &&
        typeof e.raw_data === 'object',
      e.id,
    )
  }
  const sources = new Map((d.sources ?? []).map((s) => [s.id, s]))
  for (const s of sources.values())
    check(!events.has(s.id) && strings([s.id, s.title]) && urlOK(s.source_url), 'sources ' + s.id)
  const evidence = (a: string[]) => strings(a) && a.every((id) => events.has(id) || sources.has(id))
  /** Nothing may cite an event not yet detected, or a document not yet published. */
  const known = (id: string, at: string) => {
    const event = events.get(id)
    if (event) return ordered([event.detected_at, at], id)
    const published = sources.get(id)!.occurred_at
    check(!published || Date.parse(published) <= Date.parse(at), id + ' 的发布时间晚于引用时间')
  }
  const portfolios = new Set<string>()
  for (const a of d.alerts) {
    check(
      strings([a.id, a.title, a.impact_analysis]) &&
        events.has(a.event_id) &&
        ['HIGH', 'MEDIUM', 'LOW'].includes(a.risk_level) &&
        ['PENDING', 'CONFIRMED', 'IGNORED'].includes(a.status),
      'alerts ' + a.id,
    )
    check(
      strings(a.action_recommendations) &&
        strings(a.human_confirm_items) &&
        evidence(a.evidence) &&
        Array.isArray(a.affected_holdings),
      a.id + ' 证据或持仓',
    )
    ordered([events.get(a.event_id)!.detected_at, a.at], a.id)
    for (const id of a.evidence) known(id, a.at)
    for (const h of a.affected_holdings) {
      check(
        strings([h.symbol, h.portfolio_id]) && ['direct', 'indirect'].includes(h.kind),
        'affected_holdings',
      )
      portfolios.add(h.portfolio_id)
    }
  }
  check(portfolios.size <= d.total_portfolios, 'total_portfolios')
  for (const s of d.steps)
    check(
      strings([s.agent, s.tool, s.opinion]) &&
        typeof s.vote === 'string' &&
        risks.has(s.alert_id) && evidence(s.evidence),
      'steps',
    )
  for (const p of d.pushes)
    check(strings([p.channel, p.recipient, p.message]) && risks.has(p.alert_id), 'pushes')
  for (const s of d.steps) for (const id of s.evidence) known(id, s.at)
  for (const p of d.pushes) ordered([d.alerts.find((a) => a.id === p.alert_id)!.at, p.at], p.alert_id)
  if (d.paths !== undefined) {
    check(Array.isArray(d.paths), 'paths')
    for (const p of d.paths)
      check(
        risks.has(p.alert_id) && strings(p.nodes) && p.nodes.length >= 2 && evidence(p.evidence),
        'paths',
      )
  }
  const e = d.evaluation
  if (e !== null) {
    check(
      e &&
        [e.tp, e.fp, e.fn, e.tn].every((n) => Number.isSafeInteger(n) && n >= 0) &&
        typeof e.candidate === 'string' &&
        Array.isArray(e.errors),
      'evaluation',
    )
    for (const x of e.errors)
      check(strings([x.id, x.reason]) && ['FP', 'FN'].includes(x.kind), 'evaluation.errors')
  }
  return d
}
export const initial = parseReplay(sample)

// Optional, reviewed public artifact only. Static import works without fetch or a server.
const release = import.meta.glob('./release.json', { eager: true, import: 'default' })
export const published =
  './release.json' in release ? parseReplay(release['./release.json']) : undefined

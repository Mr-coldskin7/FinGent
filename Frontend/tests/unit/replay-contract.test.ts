import { describe, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import { parseReplay } from '../../src/replay/model'
import type { ContractReplay } from '../../src/replay/contract'
import Replay from '../../src/replay/Replay.vue'
import cpiNight from '../fixtures/replay_20220913.json'
import fullCycle from '../fixtures/replay_20220913_full.json'
import benchmark from '../../../Eval/risk_blind/full_results_v1.json'

// Market figures are the real 2022-09-13 session; portfolios, votes and scores are made up.
function contract(): ContractReplay {
  const alert = (id: string, symbol: string, at: string): ContractReplay['alerts'][number] => ({
    alert_id: id,
    event_id: 'evt_20220913_META',
    title: symbol + ' 放量下跌',
    risk_level: 'HIGH',
    created_at: at,
    impact_analysis: '科技持仓承压',
    affected_holdings: [
      {
        portfolio_id: 'pf_tech',
        portfolio_name: '科技成长组合',
        symbol,
        relation: 'direct',
        transmission_path: ['US_CPI', symbol, 'pf_tech'],
      },
    ],
    action_recommendations: ['复核集中度'],
    human_confirm_items: [{ text: '核对公告' }],
    evidence: [
      { id: 'EVENT', title: symbol + ' 行情', source_type: 'market', url: '', published_at: null },
    ],
    agent_votes: [
      { agent: 'morefit', agent_label: '基本面分析师', vote: 'HOLD', summary: '观望', evidence_ids: ['EVENT'] },
      { agent: 'risk-manager', agent_label: '风控分析师', vote: 'HOLD', degraded: true },
    ],
    consultation_steps: [
      {
        timestamp: '2022-09-14T04:06:00+08:00',
        agent: 'morefit',
        agent_label: '基本面分析师',
        step_type: 'tool_call',
        title: '查询行情',
        evidence_ids: [],
      },
      {
        timestamp: '2022-09-14T04:07:00+08:00',
        agent: 'voting',
        step_type: 'vote_summary',
        title: '投票汇总',
        evidence_ids: [],
      },
    ],
    status: 'pending',
  })
  return {
    schema_version: '1.0',
    meta: { story_title: 'CPI 之夜', is_historical_replay: true, disclaimer: '仅作技术演示，不构成投资建议。' },
    portfolios: [{ portfolio_id: 'pf_tech', name: '科技成长组合' }],
    relations: [
      {
        source_id: 'US_CPI',
        source_label: '美国 CPI',
        target_id: 'META',
        relation_label: '利率影响估值',
        evidence_source: '人工整理',
        source_url: '',
      },
    ],
    events: [
      {
        event_id: 'evt_20220913_META',
        event_type: 'price_volume_anomaly',
        symbol: 'META',
        title: 'META 放量下跌',
        occurred_at: '2022-09-14T04:00:00+08:00',
        detected_at: '2022-09-14T04:05:00+08:00',
        source_name: 'Yahoo Finance',
        source_url: 'https://finance.yahoo.com/quote/META',
        raw_data: { return_1d: -0.0937, sigma_multiple: 3.85 },
      },
      {
        event_id: 'evt_20220913_US_CPI',
        event_type: 'macro_event',
        symbol: null,
        title: '美国 CPI 高于预期',
        occurred_at: '2022-09-13T20:30:00+08:00',
        detected_at: '2022-09-13T20:30:05+08:00',
        raw_data: {},
      },
    ],
    alerts: [
      alert('alt_2', 'NVDA', '2022-09-14T04:09:00+08:00'),
      alert('alt_1', 'META', '2022-09-14T04:08:00+08:00'),
    ],
    push_logs: [
      {
        alert_id: 'alt_1',
        channel: 'feishu',
        sent_at: '2022-09-14T04:08:05+08:00',
        status: 'sent',
        title: '高风险预警',
        preview_lines: ['待确认 1 项'],
      },
    ],
    evaluation: {
      positive_samples: 12,
      negative_samples: 13,
      metrics: { false_positive_rate: 0.15, false_negative_rate: 0.08 },
      error_cases: [
        { case_id: 'err_01', type: 'false_negative', what_happened: '漏报', candidate_rule: '补充别名' },
      ],
    },
  }
}

describe('team contract replay.json', () => {
  it('converts events, votes, paths, pushes and scores', () => {
    const d = parseReplay(contract())
    expect(d.mode).toBe('historical')
    expect(d.events.map((e) => e.symbol)).toEqual(['宏观', 'META'])
    expect(d.alerts.map((a) => a.id)).toEqual(['alt_1', 'alt_2'])
    expect(d.steps.filter((s) => s.vote && s.alert_id === 'alt_1').map((s) => s.vote)).toEqual([
      '观望',
      '未完成',
    ])
    expect(d.paths![0]).toEqual({
      alert_id: 'alt_1',
      nodes: ['美国 CPI', 'META', '科技成长组合'],
      evidence: ['evt_20220913_META', 'US_CPI-META'],
    })
    expect(d.pushes[0]).toMatchObject({ channel: '飞书', recipient: '已发送' })
    expect(d.evaluation).toMatchObject({ tp: 11, fp: 2, fn: 1, tn: 11 })
    expect(d.evaluation!.errors[0]!.kind).toBe('FN')
  })

  it('keeps same-named evidence of different alerts apart', () => {
    const d = parseReplay(contract())
    const title = (i: number) => d.sources!.find((s) => s.id === d.alerts[i]!.evidence[0])!.title
    expect([title(0), title(1)]).toEqual(['META 行情', 'NVDA 行情'])
  })

  it('rejects unknown evidence, evidence from the future and impossible scores', () => {
    const a = contract()
    a.alerts[0]!.agent_votes![0]!.evidence_ids = ['E99']
    expect(() => parseReplay(a)).toThrow('请检查')
    const b = contract()
    b.alerts[0]!.evidence[0]!.published_at = '2026-01-01'
    expect(() => parseReplay(b)).toThrow('请检查')
    const c = contract()
    c.evaluation!.metrics.false_positive_rate = 0.5
    expect(() => parseReplay(c)).toThrow('false_positive_rate')
  })

  it('names the problem when a required section is missing', () => {
    expect(() => parseReplay({ schema_version: '1.0', meta: {} })).toThrow('请检查')
    expect(() => parseReplay({ schema_version: '2.0' })).toThrow('schema_version')
  })

  it('replays the consultation even though it finished before the alert was issued', async () => {
    const scroll = vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
    vi.useFakeTimers()
    const app = mount(Replay, { props: { run: parseReplay(contract()) } })
    try {
      expect(app.get('.disclaimer').text()).toContain('不构成投资建议')
      await app.findAll('nav button')[3]!.trigger('click')
      expect(app.findAll('.vote')).toHaveLength(4)
      await app.get('.top button').trigger('click')
      expect(app.findAll('.investigation .step').length).toBeLessThan(8)
      expect(app.findAll('.vote')).toHaveLength(0)
    } finally {
      app.unmount()
      vi.useRealTimers()
      scroll.mockRestore()
    }
  })
})

it('recovers the exact blind matrix in both exports and renders scene six', async () => {
  const expected = benchmark.medium_plus.matrix
  expect(expected).toEqual({ tp: 11, fp: 8, fn: 3, tn: 6 })
  for (const fixture of [cpiNight, fullCycle]) {
    const score = parseReplay(fixture).evaluation!
    const { tp, fp, fn, tn } = score
    expect({ tp, fp, fn, tn }).toEqual(expected)
    expect(score.errors.map((e) => e.kind)).toEqual(['FP', 'FP', 'FP', 'FN'])
  }

  const scroll = vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
  const app = mount(Replay, { props: { run: parseReplay(cpiNight) } })
  try {
    await app.findAll('nav button')[5]!.trigger('click')
    expect(app.text()).toContain('没有风险的 14 个里，8 个报了警')
    expect(app.text()).toContain('有风险的 14 个里，3 个没报')
    expect(app.text()).toContain('MSFT 2022-04-05')
    expect(app.text()).toContain('模拟批准')
  } finally {
    app.unmount()
    scroll.mockRestore()
  }
})

// Regenerate with scripts/build_cpi_pack.py --verify --replay-dir Frontend/tests/fixtures.
it('parses the offline Sentinel CPI export with graph evidence', () => {
  const replay = parseReplay(cpiNight)
  const full = parseReplay(fullCycle)
  expect(replay.mode).toBe('historical')
  expect(full.events).toHaveLength(15)
  expect(full.paths).toHaveLength(135)
  expect(replay.events).toHaveLength(7)
  expect(replay.paths).toHaveLength(61)
  const sources = new Map(replay.sources?.map((source) => [source.id, source]))
  for (const path of replay.paths ?? []) {
    const alert = replay.alerts.find((a) => a.id === path.alert_id)!
    expect(path.evidence[0]).toBe(alert.event_id)
    for (const id of path.evidence.slice(1)) {
      expect(sources.get(id)?.source_url).toMatch(/^https:\/\//)
    }
  }

  function coverage(alerts: typeof replay.alerts) {
    const holdings = alerts.flatMap((a) => a.affected_holdings)
    const direct = new Set(
      holdings.filter((h) => h.kind === 'direct').map((h) => h.portfolio_id),
    )
    const indirect = new Set(
      holdings
        .filter((h) => h.kind === 'indirect' && !direct.has(h.portfolio_id))
        .map((h) => h.portfolio_id),
    )
    return { direct: [...direct].sort(), indirect: [...indirect].sort() }
  }
  const expected = { direct: ['pf_tech_growth'], indirect: ['pf_semi_supply'] }
  expect(coverage(replay.alerts)).toEqual(expected)
  expect(coverage(full.alerts)).toEqual({ direct: ['pf_semi_supply', 'pf_tech_growth'], indirect: [] })
  for (const suffix of ['US_CPI', 'META_anomaly', 'NVDA_anomaly']) {
    const alert = replay.alerts.find((a) => a.event_id === 'evt_20220913_' + suffix)!
    expect(coverage([alert])).toEqual(expected)
    expect(replay.paths?.some((p) => p.alert_id === alert.id && p.evidence.length > 1)).toBe(true)
  }
})

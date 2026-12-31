import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
vi.mock('@vue-flow/core', () => import('../setup-flow'));
import Workspace from '../../src/components/risk/Workspace.vue';
import { riskFlow, workflows } from '../../src/utils/studio';
import { brief, opened, requested, type Alert, type AlertDetail, type AlertSource, type FlowStep, type Material } from '../../src/utils/risk';

const at = '2026-12-29T10:00:00+08:00';
const base: Alert = {
  alert_id: 'n1', symbol: 'NVDA', title: '英伟达公告', risk_level: 'MEDIUM', created_at: at, impact_analysis: '影响', affected_holdings: [],
  action_recommendations: [], human_confirm_items: [{ id: 'c1', text: '核对仓位', checked: false, reason_type: '' }], evidence: [],
  agent_votes: [{ agent: 'sentinel-rule', agent_label: '规则', vote: 'HOLD', summary: '规则基线' }], consultation_steps: [],
  status: 'pending', resolution: null, category: 'filing', category_label: '公告', is_simulated: false, private: false, consulted: false,
} as unknown as Alert;
const bank: Alert = {
  ...base, alert_id: 'b1', symbol: null, title: '【模拟数据】拆分转账', risk_level: 'HIGH', category: 'aml', category_label: '可疑交易',
  is_simulated: true, private: true, consulted: true, agent_votes: [],
  aml_panel: {
    recommendation: '补充资料', summary: '意见不一致', reasons: [{ text: '金额接近', tx_ids: ['SIM-TX-1'] }], missing: ['合同'],
    opinions: [
      { agent: 'aml-analyst', agent_label: '交易分析员', recommendation: '建议上报', summary: '集中转出', reasons: [], rejected_tx_ids: ['SIM-TX-9'], error: '' },
      { agent: 'aml-sceptic', agent_label: '反方复核员', recommendation: null, summary: '', reasons: [], rejected_tx_ids: [], error: '超时' },
    ],
  },
} as unknown as Alert;
const flow = (over: Partial<Record<string, FlowStep['state']>> = {}): FlowStep[] =>
  ['预警', '关联对象', '分级', '会诊', '人工确认', '推送'].map((step) => ({ step, state: over[step] ?? 'done', text: `${step}说明`, at: null }));

const material = (kind: string, title: string, over = {}): Material => ({ kind, label: '付款记录', title, detail: '', date: '2026-12-01', alert_id: '', simulated: false, for_roles: true, ...over });
const materials = [material('payment', '付给甲公司'), material('alert', '拆分转账', { alert_id: 'b1' })];

function source(over: Partial<AlertSource> = {}) {
  const details: Record<string, AlertDetail> = {
    n1: { alert: base, event: {}, flow: flow({ 会诊: 'none', 人工确认: 'waiting', 推送: 'dry_run' }) },
    b1: { alert: bank, event: {}, flow: flow({ 人工确认: 'waiting', 推送: 'none' }) },
  };
  return {
    list: vi.fn(async () => ({
      alerts: [bank, base], counts: { pending: 1, simulated: 1 },
      categories: [{ id: 'filing', label: '公告', count: 1 }, { id: 'aml', label: '可疑交易', count: 1 }],
    })),
    detail: vi.fn(async (id: string) => details[id]!),
    decide: vi.fn(async () => {}),
    team: vi.fn(async () => ({ materials, roles: ['risk-manager', 'morefit'], edges: [] as [string, string][] })),
    live: false,
    ...over,
  };
}
const button = (w: ReturnType<typeof mount>, text: string) => w.findAll('button').find((b) => b.text() === text);

enableAutoUnmount(afterEach);
beforeEach(() => {
  opened.value = null;
  requested.value = null;
  workflows.value = [];
  riskFlow.value = null;
  localStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

it('所有来源在同一个列表，模拟数据有标记，筛选交给后端', async () => {
  const s = source();
  const w = mount(Workspace, { props: { source: s } });
  await flushPromises();
  const rows = w.findAll('[data-testid=alert-row]');
  expect(rows.map((r) => r.text().includes('模拟数据'))).toEqual([true, false]);
  // The most urgent one is already open.
  expect(s.detail).toHaveBeenCalledWith('b1');
  await w.get('[data-test=filter]').trigger('click');
  await w.get('select[aria-label="来源"]').setValue('aml');
  await w.get('select[aria-label="等级"]').setValue('HIGH');
  await flushPromises();
  expect(s.list).toHaveBeenLastCalledWith({ category: 'aml', risk_level: 'HIGH', status: 'pending' });
  await button(w, '已处理')!.trigger('click');
  await flushPromises();
  expect(s.list).toHaveBeenLastCalledWith({ category: 'aml', risk_level: 'HIGH', status: 'handled' });
});

it('链路显示数据源、角色和各环节的实际状态，点数据源只看它的材料', async () => {
  opened.value = 'n1';
  const w = mount(Workspace, { props: { source: source() } });
  await flushPromises();
  // What happened and the decision come first, the chain is the second tab.
  expect(w.find('.review').exists()).toBe(true);
  expect(w.find('[data-node]').exists()).toBe(false);
  await w.get('[data-test=process]').trigger('click');
  const step = (name: string) => w.get(`[data-node="${name}"] [data-state]`).attributes('data-state');
  expect(['预警', '分级', '人工确认', '推送'].map(step)).toEqual(['done', 'done', 'waiting', 'dry_run']);
  expect(w.text()).not.toContain('规则基线');
  const edges = w.get('[data-edges]').attributes('data-edges')!;
  // Only a source with records feeds the roles.
  expect(edges).toContain('source:payment>risk-manager');
  expect(edges).not.toContain('source:feed>');
  expect(edges).toContain('morefit>分级');
  expect(w.findAll('.materials details')).toHaveLength(2);
  await w.get('[data-node="source:payment"]').trigger('click');
  expect(w.findAll('.materials details').map((d) => d.text())).toEqual([expect.stringContaining('付给甲公司')]);
});

it('可疑交易显示会诊意见，三种结论都能提交，没完成的角色照实写', async () => {
  const s = source();
  opened.value = 'b1';
  const w = mount(Workspace, { props: { source: s } });
  await flushPromises();
  const panel = w.get('[data-testid=aml-result]').text();
  expect(panel).toContain('补充资料');
  expect(panel).toContain('SIM-TX-1');
  expect(panel).toContain('反方复核员，没有完成');
  expect(w.text()).not.toContain('受影响的仓位');
  await w.get('textarea, .review input:not([type=checkbox])').setValue('备注');
  await button(w, '升级合规上报')!.trigger('click');
  await flushPromises();
  expect(s.decide).toHaveBeenCalledWith('b1', { action: 'confirm', decision: 'escalated', checked: [], note: '备注' });
  await button(w, '标记误报')!.trigger('click');
  await flushPromises();
  expect(s.decide).toHaveBeenLastCalledWith('b1', expect.objectContaining({ action: 'ignore' }));
});

it('只读数据没有会诊和确认按钮', async () => {
  opened.value = 'b1';
  const w = mount(Workspace, { props: { source: source({ decide: undefined }) } });
  await flushPromises();
  expect(w.find('[data-testid=aml-result]').exists()).toBe(true);
  for (const name of ['确认可疑', '升级合规上报', '标记误报', '重新会诊']) expect(button(w, name)).toBeUndefined();
});

it('取数失败要显示出来，不当成没有预警', async () => {
  const w = mount(Workspace, { props: { source: source({ list: vi.fn(async () => { throw new Error('读取失败'); }) }) } });
  await flushPromises();
  expect(w.find('[role=alert]').exists()).toBe(true);
  expect(w.text()).not.toContain('没有符合条件的预警');
});

const step = { timestamp: '2026-12-29T10:00:00+08:00', agent: 'risk-manager', agent_label: '风控分析师', step_type: 'tool_call', title: '检索行情', detail: '收盘 141' };
const alert = {
  category: 'market', consulted: true,
  alert_id: 'a', symbol: 'NVDA', title: '英伟达大跌', risk_level: 'HIGH', created_at: step.timestamp, impact_analysis: '影响说明', affected_holdings: [],
  action_recommendations: [], human_confirm_items: [{ id: 'c1', text: '核对仓位', checked: false }], evidence: [], agent_votes: [{ agent: 'risk-manager', agent_label: '风控分析师', vote: 'REDUCE', summary: '先降仓' }], consultation_steps: [step],
  status: 'pending', resolution: null, risk_score: 5, risk_drivers: [], stress_tests: [],
};
const json = (b: unknown) => new Response(JSON.stringify(b));

function setup(saved: unknown[] = []) {
  let push!: (m: unknown) => void, close!: () => void;
  const body = new ReadableStream({ start(c) {
    // Split in the middle of a character: chunks do not respect message borders.
    push = (m) => { const b = new TextEncoder().encode(`data: ${JSON.stringify(m)}\r\n\r\n`); c.enqueue(b.slice(0, b.length - 9)); c.enqueue(b.slice(b.length - 9)); };
    close = () => c.close();
  } });
  const sent: [string, RequestInit | undefined][] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    sent.push([url, init]);
    if (url.includes('/scan')) return json({ scanned_at: step.timestamp, portfolios: ['样例'], failed: [], holdings: [
      { symbol: 'NVDA', name: '英伟达', as_of: '2026-12-28', return_1d: -0.08, sigma: 3, triggers: ['volatility_2sigma'], event: { event_id: 'e1', title: '英伟达大跌' } }] });
    if (url.endsWith('/stream')) return new Response(body);
    if (url.endsWith('/alerts/a/confirm')) return json({ alert: { ...alert, status: 'confirmed', resolution: { resolved_at: step.timestamp } } });
    if (url.endsWith('/alerts/a')) return json({ alert, event: {}, flow: flow({ 人工确认: 'waiting' }) });
    if (url.includes('/materials')) return json({ materials, roles: ['risk-manager'], edges: [] });
    return json({ alerts: [], categories: [], counts: { pending: 0, simulated: 0 }, workflows: saved });
  }));
  return { w: mount(Workspace), push: (m: unknown) => push(m), close: () => close(), sent };
}

const body = (sent: [string, RequestInit | undefined][]) => JSON.parse(String(sent.find(([u]) => u.endsWith('/stream'))![1]!.body));

it('点持仓发起会诊，节点跟着真实进度变，结论出来后能人工确认', async () => {
  const { w, push, close, sent } = setup();
  await flushPromises();
  await w.get('button[title="对英伟达发起会诊"]').trigger('click');
  await flushPromises();
  expect(body(sent).event.event_id).toBe('e1');

  push({ type: 'stage', t_ms: 1, stage: 'agent_start', agent: 'risk-manager' });
  push({ type: 'tool', t_ms: 2, agent: 'risk-manager', title: '检索行情' });
  await flushPromises();
  const node = () => w.get('[data-node="risk-manager"]').text();
  expect(node()).toContain('检索行情');
  expect(w.find('article').exists()).toBe(false);

  push({ type: 'steps', t_ms: 3000, steps: [step] });
  push({ type: 'stage', t_ms: 4000, stage: 'agent_done', agent: 'risk-manager', vote: 'REDUCE' });
  push({ type: 'result', alert_id: 'a' });
  close();
  await flushPromises();
  // The conclusion opens by itself; the way there stays one click away.
  const confirmShown = button(w, '确认预警');
  expect(confirmShown).toBeDefined();
  await w.get('[data-test=process]').trigger('click');
  expect(w.get('.log').text()).toContain('收盘 141');
  expect(node()).toContain('减仓');
  await button(w, '结论')!.trigger('click');

  const confirm = button(w, '确认预警')!;
  expect(confirm.attributes('disabled')).toBeDefined();
  await w.get('.review input[type=checkbox]').setValue(true);
  await confirm.trigger('click');
  await flushPromises();
  expect(sent.some(([u]) => u.endsWith('/alerts/a/confirm'))).toBe(true);
});

it('默认用保存的风控工作流，并把数据源连线一起发出去', async () => {
  const { w, sent } = setup([
    { id: 'chat', name: '问答', nodes: [{ agent: 'morefit', x: 0, y: 0 }], edges: [] },
    { id: 'r', name: '风控', mode: 'risk', nodes: ['source:payment', 'risk-manager'].map((agent) => ({ agent, x: 0, y: 0 })), edges: [['source:payment', 'risk-manager']] },
  ]);
  await flushPromises();
  await w.get('[aria-label="事件内容"]').setValue('消息');
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(body(sent).workflow).toEqual({ nodes: ['risk-manager'], edges: [], inputs: [['payment', 'risk-manager']] });
});

it('连接中断时说明没有结论，不留下假的进行中', async () => {
  const { w, push, close } = setup();
  await flushPromises();
  await w.get('[aria-label="事件内容"]').setValue('台积电下调资本开支');
  await w.get('form').trigger('submit');
  await flushPromises();
  push({ type: 'stage', t_ms: 1, stage: 'agent_start', agent: 'risk-manager' });
  close();
  await flushPromises();
  expect(w.get('[role=alert]').text()).toContain('没有收到结论');
  expect(w.get('[data-node="risk-manager"]').text()).toContain('未完成');
});

it('可疑交易会诊只发预警编号，不带工作流', async () => {
  requested.value = { alert_id: 'b1', aml: true, title: '拆分转账' };
  const { sent } = setup([{ id: 'r', name: '风控', mode: 'risk', nodes: [{ agent: 'morefit', x: 0, y: 0 }], edges: [] }]);
  await flushPromises();
  expect(body(sent)).toEqual({ alert_id: 'b1' });
});

it('日志摘要不甩原始 JSON，取数失败要直说', () => {
  const s = (detail: string, title = '检索行情', step_type = 'tool_call') => brief({ ...step, detail, title, step_type });
  expect(s('{"symbol": "NVDA"}')).toMatchObject({ text: '已取得数据', failed: false });
  expect(s('{"status": "error", "message": "403"}')).toMatchObject({ text: '没有取到数据', failed: true });
  expect(s('超时', '检索行情（失败）').failed).toBe(true);
  expect(s('理由', '提交结论：REDUCE', 'finding')).toEqual({ title: '提交结论：减仓', text: '理由', failed: false });
});

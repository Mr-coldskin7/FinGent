import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils';
import { defineComponent, h, KeepAlive, ref } from 'vue';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import LiveDesk from '../../src/components/risk/LiveDesk.vue';
import Overview from '../../src/components/risk/Overview.vue';
import { opened, requested, type Alert, type AlertDetail, type AlertSource, type FlowStep } from '../../src/utils/risk';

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
  ['发现', '关联对象', '分级', '会诊', '人工确认', '推送'].map((step) => ({ step, state: over[step] ?? 'done', text: `${step}说明`, at: null }));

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
    consult: vi.fn(),
    ...over,
  };
}
const button = (w: ReturnType<typeof mount>, text: string) => w.findAll('button').find((b) => b.text() === text);

enableAutoUnmount(afterEach);
beforeEach(() => {
  opened.value = null;
  requested.value = null;
});
afterEach(() => vi.unstubAllGlobals());

it('所有来源在同一个列表，模拟数据有标记，筛选交给后端', async () => {
  const s = source();
  const w = mount(Overview, { props: { source: s } });
  await flushPromises();
  const rows = w.findAll('[data-testid=alert-row]');
  expect(rows.map((r) => r.text().includes('模拟数据') && r.find('.tag').exists())).toEqual([true, false]);
  await w.get('select[aria-label="来源"]').setValue('aml');
  await w.get('select[aria-label="等级"]').setValue('HIGH');
  await flushPromises();
  expect(s.list).toHaveBeenLastCalledWith({ category: 'aml', risk_level: 'HIGH', status: '' });
});

it('六个环节按实际状态显示，没会诊的可以发起会诊', async () => {
  const s = source();
  opened.value = 'n1';
  const w = mount(Overview, { props: { source: s } });
  await flushPromises();
  expect(w.findAll('[data-state]').map((x) => x.attributes('data-state'))).toEqual(['done', 'done', 'done', 'none', 'waiting', 'dry_run']);
  // The rule baseline is not a consultation vote.
  expect(w.text()).not.toContain('规则基线');
  await button(w, '发起会诊')!.trigger('click');
  expect(s.consult).toHaveBeenCalledWith(base);
});

it('可疑交易显示会诊意见，三种结论都能提交，没完成的角色照实写', async () => {
  const s = source();
  opened.value = 'b1';
  const w = mount(Overview, { props: { source: s } });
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

it('从别的标签打开一条预警时显示详情，不退回列表', async () => {
  const s = source();
  const shown = ref(true);
  const w = mount(defineComponent(() => () => h(KeepAlive, () => (shown.value ? h(Overview, { source: s }) : h('i')))));
  await flushPromises();
  shown.value = false;
  await flushPromises();
  opened.value = 'n1';
  await flushPromises();
  shown.value = true;
  await flushPromises();
  expect(s.detail).toHaveBeenCalledWith('n1');
  expect(w.findAll('[data-state]')).toHaveLength(6);
});

it('只读数据没有会诊和确认按钮', async () => {
  opened.value = 'b1';
  const w = mount(Overview, { props: { source: source({ decide: undefined, consult: undefined }) } });
  await flushPromises();
  expect(w.find('[data-testid=aml-result]').exists()).toBe(true);
  for (const name of ['确认可疑', '升级合规上报', '标记误报', '重新会诊']) expect(button(w, name)).toBeUndefined();
});

it('取数失败要显示出来，不当成没有预警', async () => {
  const w = mount(Overview, { props: { source: source({ list: vi.fn(async () => { throw new Error('读取失败'); }) }) } });
  await flushPromises();
  expect(w.find('[role=alert]').exists()).toBe(true);
  expect(w.text()).not.toContain('没有符合条件的预警');
});

it('可疑交易会诊只发预警编号，环节里没有投票和压力测试', async () => {
  const sent: unknown[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith('/stream')) {
      sent.push(JSON.parse(String(init!.body)));
      return new Response(new ReadableStream({ start() {} }));
    }
    return new Response(JSON.stringify({ scanned_at: at, portfolios: [], failed: [], holdings: [], alerts: [], workflows: [] }));
  }));
  requested.value = { alert_id: 'b1', aml: true, title: '拆分转账' };
  const w = mount(LiveDesk);
  await flushPromises();
  expect(sent).toHaveLength(1);
  expect(sent[0]).toMatchObject({ alert_id: 'b1' });
  expect(sent[0]).not.toHaveProperty('event');
  expect(w.text()).toContain('汇总意见');
  expect(w.text()).not.toContain('压力测试');
});

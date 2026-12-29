import { flushPromises, mount } from '@vue/test-utils';
import { expect, it, vi } from 'vitest';
import LiveDesk from '../../src/components/risk/LiveDesk.vue';
import { brief } from '../../src/utils/risk';

const step = { timestamp: '2026-12-29T10:00:00+08:00', agent: 'risk-manager', agent_label: '风控分析师', step_type: 'tool_call', title: '检索行情', detail: '收盘 141' };
const alert = {
  alert_id: 'a', symbol: 'NVDA', title: '英伟达大跌', risk_level: 'HIGH', created_at: step.timestamp, impact_analysis: '影响说明', affected_holdings: [],
  action_recommendations: [], human_confirm_items: [{ id: 'c1', text: '核对仓位', checked: false }], evidence: [], agent_votes: [{ agent: 'risk-manager', agent_label: '风控分析师', vote: 'REDUCE', summary: '先降仓' }], consultation_steps: [step],
  status: 'pending', resolution: null, risk_score: 5, risk_drivers: [], stress_tests: [],
};
const json = (b: unknown) => new Response(JSON.stringify(b));

function setup() {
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
    if (url.endsWith('/alerts/a')) return json({ alert });
    return json({ alerts: [], workflows: [] });
  }));
  return { w: mount(LiveDesk), push: (m: unknown) => push(m), close: () => close(), sent };
}

it('点异动后逐条显示真实进度，再给出结论并保存人工确认', async () => {
  const { w, push, close, sent } = setup();
  await flushPromises();
  await w.get('button[title="对英伟达发起会诊"]').trigger('click');
  await flushPromises();
  expect(JSON.parse(String(sent.find(([u]) => u.endsWith('/stream'))![1]!.body)).event.event_id).toBe('e1');

  push({ type: 'stage', t_ms: 1, stage: 'agent_start', agent: 'risk-manager' });
  push({ type: 'tool', t_ms: 2, agent: 'risk-manager', title: '检索行情' });
  await flushPromises();
  expect(w.get('.seat').text()).toContain('检索行情');
  expect(w.find('article').exists()).toBe(false);

  push({ type: 'steps', t_ms: 3000, steps: [step] });
  push({ type: 'stage', t_ms: 4000, stage: 'agent_done', agent: 'risk-manager', vote: 'REDUCE' });
  push({ type: 'result', alert_id: 'a' });
  close();
  await flushPromises();
  expect(w.get('.log').text()).toContain('收盘 141');
  expect(w.get('.seat').text()).toContain('减仓');

  const confirm = w.findAll('button').find((b) => b.text() === '确认预警')!;
  expect(confirm.attributes('disabled')).toBeDefined();
  await w.get('.review input[type=checkbox]').setValue(true);
  await confirm.trigger('click');
  await flushPromises();
  expect(w.get('.review').text()).toContain('已确认');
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
  expect(w.get('.seat').text()).toContain('未完成');
});

it('日志摘要不甩原始 JSON，取数失败要直说', () => {
  const s = (detail: string, title = '检索行情', step_type = 'tool_call') => brief({ ...step, detail, title, step_type });
  expect(s('{"symbol": "NVDA"}')).toMatchObject({ text: '已取得数据', failed: false });
  expect(s('{"status": "error", "message": "403"}')).toMatchObject({ text: '没有取到数据', failed: true });
  expect(s('超时', '检索行情（失败）').failed).toBe(true);
  expect(s('理由', '提交结论：REDUCE', 'finding')).toEqual({ title: '提交结论：减仓', text: '理由', failed: false });
});

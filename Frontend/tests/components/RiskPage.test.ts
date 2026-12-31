import tapes from '../../src/site/consult-demo.json';
import { SPEED, caseItems, caseTime, ending, items, reset, took } from '../../src/site/review-tape';
import { flushPromises, mount } from '@vue/test-utils';
import { recorded } from '../../src/site/recorded';
import { afterEach, expect, it, vi } from 'vitest';
import feeds from '../../public/rss.json';
import RiskPage from '../../src/site/RiskPage.vue';
import Site from '../../src/site/Site.vue';

vi.mock('@vue-flow/core', () => import('../setup-flow'));
vi.mock('../../src/replay/Replay.vue', () => ({ __esModule: true, default: { template: '<div data-replay />' } }));
afterEach(() => {
  vi.unstubAllGlobals();
  reset();
  history.replaceState(null, '', '/');
});
it('评委只看这一页：数字在最上面，监控和成绩是其中两栏，旧链接直接打开对应的一栏', async () => {
  vi.stubGlobal('fetch', async () => new Response('', { status: 404 }));
  history.replaceState(null, '', '/#/risk');
  const w = mount(Site);
  await flushPromises();
  expect(w.get('.numbers').text()).toContain('74% → 11%');
  const links = w.findAll('header nav a').map((a) => a.attributes('href'));
  expect(links).toContain('#/risk');
  expect(links).not.toContain('#/eval');
  expect(links).not.toContain('#/monitor');
  const open = () => w.get('.risk [aria-selected=true]').text();
  expect(open()).toBe('审查');
  await w.get('.numbers button').trigger('click');
  expect(open()).toBe('评测成绩');
  expect(w.find('tr.ours').exists()).toBe(true);
  for (const [hash, name] of [['#/monitor', '实时监控'], ['#/eval', '评测成绩'], ['#/risk', '审查']]) {
    history.replaceState(null, '', `/${hash}`);
    dispatchEvent(new Event('hashchange'));
    await flushPromises();
    expect(open()).toBe(name);
  }
  w.unmount();
});
const tab = (w: ReturnType<typeof mount>, name: string) => w.findAll('.risk [role=tab]').find((b) => b.text() === name)!;

it('官网有单独的风险指挥中心页，可疑交易不连后端也能复核', async () => {
  const fetchMock = vi.fn(async () => Response.json(feeds));
  vi.stubGlobal('fetch', fetchMock);
  history.replaceState(null, '', '/#/risk');
  const w = mount(Site);
  await flushPromises();
  expect(w.get('h1').text()).toBe('风险指挥中心');
  await tab(w, '银行流水').trigger('click');
  expect(w.findAll('[data-testid="aml-case-card"]')).toHaveLength(3);
  expect(w.text()).toContain('模拟数据');
  await w.findAll('button').find((b) => b.text() === '标记误报')!.trigger('click');
  expect(w.get('[data-testid="detail-status"]').text()).toBe('已标记误报');
  expect(w.get('[data-testid="pending-count"]').text()).toBe('2');

  await tab(w, '会诊回放').trigger('click');
  await vi.waitFor(() => expect(w.find('[data-replay]').exists()).toBe(true));
  // Coming back keeps the decision, and nothing but the feed snapshot was requested.
  await tab(w, '银行流水').trigger('click');
  expect(w.get('[data-testid="pending-count"]').text()).toBe('2');
  expect(fetchMock.mock.calls).toEqual([['./rss.json', { cache: 'no-store' }]]);
  w.unmount();
});

it('改关键词会重新标出会预警的公告，不安全的链接不可点', async () => {
  const items = [
    { title: 'Officials said nothing', url: 'javascript:alert(1)', published_at: '2026-12-30T10:00:00+08:00' },
    { title: 'AI fraud case', url: 'https://x.example/1', published_at: '2026-12-29T10:00:00+08:00' },
  ];
  vi.stubGlobal('fetch', async () => Response.json({ schema_version: '1.0', checked_at: '2026-12-30T10:00:00+08:00', feeds: [{ name_zh: '甲', name_en: 'A', url: 'u', ok: true, read_at: null, items }] }));
  const w = mount(RiskPage);
  await flushPromises();
  await tab(w, '信息源').trigger('click');
  await w.get('.words input').setValue('AI');
  expect(w.text()).toContain('2 条里有 1 条会触发预警');
  expect(w.findAll('.items a').map((a) => a.attributes('href'))).toEqual(['https://x.example/1']);
});

it('公告读取不到时说明，不影响其他部分', async () => {
  vi.stubGlobal('fetch', async () => new Response('', { status: 404 }));
  const w = mount(RiskPage);
  await flushPromises();
  await tab(w, '信息源').trigger('click');
  expect(w.get('[role="alert"]').text()).toContain('暂时读取不到');
});

it('风险指挥中心在浏览器里筛选和下结论，会诊没有做过就不显示做过', async () => {
  vi.stubGlobal('fetch', async () => new Response('', { status: 404 }));
  const w = mount(RiskPage);
  await flushPromises();
  const all = w.findAll('[data-testid=alert-row]').length;
  await w.get('[data-test=filter]').trigger('click');
  await w.get('select[aria-label="来源"]').setValue('payment');
  await flushPromises();
  const rows = w.findAll('[data-testid=alert-row]');
  expect(rows.length).toBeGreaterThan(0);
  expect(rows.length).toBeLessThan(all);
  expect(rows.every((r) => r.text().includes('模拟数据'))).toBe(true);
  // Every source that found something is part of the chain.
  await rows[0]!.trigger('click');
  await flushPromises();
  await w.findAll('button').find((b) => b.text() === '核实无误，放行')!.trigger('click');
  await flushPromises();
  expect(w.text()).toContain('核实无误，已放行');
  await w.get('[data-test=process]').trigger('click');
  expect(w.get('[data-node="人工确认"]').text()).toContain('你在这个页面做了结论');
});

it('没有免费额度时播放录好的会诊，写明是录的，之后能自己确认', async () => {
  vi.stubGlobal('fetch', async () => new Response('', { status: 404 }));
  vi.useFakeTimers();
  const w = mount(RiskPage);
  await flushPromises();
  await w.findAll('[data-testid=alert-row]')[0]!.trigger('click');
  await flushPromises();
  await w.findAll('button').find((b) => b.text() === '发起会诊')!.trigger('click');
  await vi.advanceTimersByTimeAsync(20_000);
  await flushPromises();
  vi.useRealTimers();
  expect(w.get('[data-test=note]').text()).toContain('预先录好');
  expect(w.get('article').text()).toContain(Object.values(tapes)[0]!.chair.slice(0, 20));
  expect(w.findAll('button').some((b) => b.text() === '确认预警')).toBe(true);
  w.unmount();
});

it('每条演示预警都有录好的会诊，角色齐全', async () => {
  const { alerts } = await recorded.list({ category: '', risk_level: '', status: '' });
  for (const a of alerts) {
    const tape = (tapes as Record<string, { roles: Record<string, { text: string; call: string | null }>; chair: string }>)[a.alert_id]!;
    expect(Object.keys(tape.roles)).toEqual((await recorded.team(a.alert_id)).roles);
    expect(Object.values(tape.roles).every((r) => r.text && r.call) && tape.chair).toBeTruthy();
  }
});

it('审查页播放录好的一次审查，写明真实和模拟的部分，决定只留在页面里', async () => {
  const fetchMock = vi.fn(async (_url: string) => new Response('', { status: 404 }));
  vi.stubGlobal('fetch', fetchMock);
  HTMLDialogElement.prototype.showModal ??= () => undefined;
  vi.useFakeTimers();
  const w = mount(RiskPage, { attachTo: document.body });
  await flushPromises();
  const board = w.get('.board');
  expect(w.text()).toContain('基金、持仓和付款是模拟的');
  expect(board.get('[data-test=sum]').text()).toContain('会播放录好的审查');
  await board.get('[data-n=payment] button').trigger('click');
  await flushPromises();
  expect(w.get('dialog').text()).toContain('模拟数据');

  await board.get('[data-test=run]').trigger('click');
  await vi.advanceTimersByTimeAsync((took * 1000) / SPEED + 1000);
  await flushPromises();
  const found = board.findAll('[data-test=matter]');
  expect(found).toHaveLength(new Set(items.value.map((i) => i.key)).size);
  expect(board.get('[data-test=chain]').text()).toContain(ending.review.chain!.summary.slice(0, 20));
  await found.find((m) => m.text().includes('模拟数据'))!.trigger('click');
  await board.findAll('button').find((b) => b.text() === '拒绝付款')!.trigger('click');
  await flushPromises();
  expect(board.findAll('[data-test=matter]').some((m) => m.text().includes('已处理'))).toBe(true);
  expect(fetchMock.mock.calls.map(([u]) => u)).toEqual(['./rss.json']);
  vi.useRealTimers();
  w.unmount();
});

it('案例里每条真实消息都有原文链接，且不晚于案例的时间', () => {
  for (const i of caseItems) {
    expect(i.simulated ? i.url === '' : /^https:/.test(i.url)).toBe(true);
    expect(i.date <= caseTime.slice(0, 10)).toBe(true);
  }
});

it('加了自己的信息源就不再播放录像；没有免费额度时说明，恢复后可以再看', async () => {
  HTMLDialogElement.prototype.showModal ??= () => undefined;
  vi.stubGlobal('fetch', async () => Response.json(feeds));
  const w = mount(RiskPage, { attachTo: document.body });
  await flushPromises();
  await w.findAll('.board button').find((b) => b.text().includes('导入信息源'))!.trigger('click');
  await flushPromises();
  await w.findAll('dialog button').find((b) => b.text() === '香港金管局公告')!.trigger('click');
  await flushPromises();
  expect(w.get('[data-n="feed:own1"]').text()).toContain('3 条');
  // This build has no free service.
  expect(w.get('[data-test=problem]').text()).toContain('暂时用不了');
  await w.findAll('button').find((b) => b.text() === '恢复原来的案例')!.trigger('click');
  await flushPromises();
  expect(w.find('[data-n="feed:own1"]').exists()).toBe(false);
  expect(w.get('[data-test=sum]').text()).toContain('会播放录好的审查');
  w.unmount();
});

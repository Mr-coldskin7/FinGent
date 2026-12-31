import { flushPromises, mount } from '@vue/test-utils';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import ReviewBoard from '../../src/components/risk/ReviewBoard.vue';

const today = new Date();
const date = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, '0')}-${String(today.getDate()).padStart(2, '0')}`;
const item = { alert_id: 'a1', key: 'NVDA', symbol: 'NVDA', title: '新闻', kind: 'news', level: 'HIGH', who: 'held', date, simulated: false };
const skill = (name: string, label: string, covers: string[]) => ({ name, label, description: '', covers, tools: [], body: '要求', enabled: true, builtin: true, changed: false });
const matter = {
  key: 'NVDA', title: '只是评论文章', symbol: 'NVDA', kinds: ['news'], alert_ids: ['a1'], who: 'held', date, rule_level: 'HIGH', simulated: false,
  done: true, level: 'LOW', why: '事件核实判低，复核没有反对', relation: [], open: ['a1'], decided: null,
  opinions: [{ reviewer: 'n', label: '事件核实', headline: '', level: 'LOW', summary: '没有新事件', facts: [{ text: '一条事实', sources: ['S1'] }], unknown: ['问公司'], error: '' }],
  sources: { S1: { title: '原文标题', detail: '原文', date, url: 'javascript:alert(1)', alert_id: 'a1' } },
};
const chain = { summary: '只有一件事要看', links: [], first: 'NVDA', first_why: '它最急', error: '' };
const calls: [string, string, unknown][] = [];
let decided = false;

beforeEach(() => {
  calls.length = 0;
  decided = false;
  localStorage.clear();
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const path = url.replace(/^.*\/api\/v1/, '');
    calls.push([init?.method ?? 'GET', path, init?.body ? JSON.parse(String(init.body)) : null]);
    if (path === '/risk/review/run') {
      const say = [{ type: 'plan', review_id: 'r', matters: [{ ...matter, done: false }] }, { type: 'matter', matter }, { type: 'done', review: { review_id: 'r', started_at: `${date}T10:00:00+08:00`, finished: true, matters: [matter], chain } }];
      return new Response(say.map((m) => `data: ${JSON.stringify(m)}\n\n`).join(''));
    }
    if (path.endsWith('/ignore')) decided = true;
    return Response.json({
      success: true, items: decided ? [] : [item], sources: [], suggested: [], tools: [], alert: {},
      skills: [skill('n', '事件核实', ['news']), skill('c', '反方复核', ['check']), skill('l', '链路分析', ['chain'])],
      review: decided ? { review_id: 'r', started_at: '', finished: true, matters: [{ ...matter, open: [], decided: { status: 'ignored' } }], chain } : null,
    });
  });
});
afterEach(() => vi.unstubAllGlobals());

it('选好范围一次交给整条链路，点开一件事后由人决定', async () => {
  const w = mount(ReviewBoard, { props: { shown: true }, attachTo: document.body });
  await flushPromises();
  expect(w.get('[data-test=sum]').text()).toContain('选中 1 条消息，合并成 1 件事，由 2 个角色');
  await w.get('[data-test=run]').trigger('click');
  await flushPromises();
  expect(calls.find(([, p]) => p === '/risk/review/run')![2]).toEqual({ alert_ids: ['a1'] });
  expect(w.get('[data-test=chain]').text()).toContain('只有一件事要看');
  await w.get('[data-test=matter]').trigger('click');
  await w.get('.cite').trigger('click');
  expect(w.get('.source').text()).toContain('原文标题');
  expect(w.find('.source a').exists()).toBe(false);
  await w.findAll('button').find((b) => b.text() === '不是风险')!.trigger('click');
  await flushPromises();
  expect(calls.some(([m, p]) => m === 'POST' && p === '/alerts/a1/ignore')).toBe(true);
  expect(w.get('[data-test=matter]').text()).toContain('已处理');
  w.unmount();
});

it('不选任何信息源就不能开始；点信息源逐条查看', async () => {
  const w = mount(ReviewBoard, { props: { shown: true } });
  await flushPromises();
  await w.get('[data-n=news] button').trigger('click');
  expect(w.emitted('list')).toEqual([['news']]);
  await w.get('[data-n=news] input').trigger('change');
  expect(w.get('[data-test=problem]').text()).toContain('没有内容');
  expect(w.get('[data-test=run]').attributes('disabled')).toBeDefined();
  w.unmount();
});

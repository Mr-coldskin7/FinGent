import { flushPromises, mount } from '@vue/test-utils';
import { afterEach, expect, it, vi } from 'vitest';
import feeds from '../../public/rss.json';
import RiskPage from '../../src/site/RiskPage.vue';
import Site from '../../src/site/Site.vue';

vi.mock('../../src/replay/Replay.vue', () => ({ __esModule: true, default: { template: '<div data-replay />' } }));
afterEach(() => {
  vi.unstubAllGlobals();
  history.replaceState(null, '', '/');
});
const tab = (w: ReturnType<typeof mount>, name: string) => w.findAll('.risk > nav button').find((b) => b.text() === name)!;

it('官网有单独的风险指挥中心页，可疑交易不连后端也能复核', async () => {
  const fetchMock = vi.fn(async () => Response.json(feeds));
  vi.stubGlobal('fetch', fetchMock);
  history.replaceState(null, '', '/#/risk');
  const w = mount(Site);
  await flushPromises();
  expect(w.get('h1').text()).toBe('风险指挥中心');
  expect(w.findAll('[data-testid="aml-case-card"]')).toHaveLength(3);
  expect(w.text()).toContain('模拟数据');
  await w.findAll('button').find((b) => b.text() === '标记误报')!.trigger('click');
  expect(w.get('[data-testid="detail-status"]').text()).toBe('已标记误报');
  expect(w.get('[data-testid="pending-count"]').text()).toBe('2');

  await tab(w, '会诊回放').trigger('click');
  await vi.waitFor(() => expect(w.find('[data-replay]').exists()).toBe(true));
  // Coming back keeps the decision, and nothing but the feed snapshot was requested.
  await tab(w, '可疑交易').trigger('click');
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

import { flushPromises, mount } from '@vue/test-utils';
import { beforeEach, expect, it, vi } from 'vitest';
import { requested } from '../../src/utils/risk';

const apiFetch = vi.fn();
vi.mock('../../src/utils/api', () => ({ API_BASE: '', apiFetch: (...args: unknown[]) => apiFetch(...args) }));
import RssPanel from '../../src/components/risk/RssPanel.vue';

const source = {
  id: 's1', name: '美联储', url: 'https://fed.example/f', mode: 'keywords', keywords: ['加息'], symbols: ['NVDA'],
  push: false, paused: false, last_checked_at: '2026-12-30T10:00:00+08:00', last_ok_at: '2026-12-30T10:00:00+08:00', last_error: null,
};
const row = { title: '宣布加息', url: 'https://fed.example/1', published_at: '2026-12-30T09:00:00+08:00', matched: true, words: ['加息'] };
let sources: unknown[];
let answers: Record<string, () => Response>;

beforeEach(() => {
  sources = [];
  requested.value = null;
  answers = {
    'GET /rss/sources': () => Response.json({ sources, suggested: [{ name_zh: '美联储公告', name_en: 'Fed', url: 'https://fed.example/f' }], limit: 20 }),
    'POST /rss/preview': () => Response.json({ title: 'FRB', total: 12, matched: 1, items: [row] }),
    'POST /rss/sources': () => Response.json({ source }),
    'GET /rss/sources/s1/items': () => Response.json({ items: [{ ...row, alert_id: null, event: { event_id: 'evt_rss_1' } }] }),
  };
  apiFetch.mockReset().mockImplementation(async (url: string, init?: RequestInit) =>
    answers[`${init?.method ?? 'GET'} ${url.replace('/api/v1', '')}`]!());
});
const sent = (path: string, method = 'POST') => {
  const call = apiFetch.mock.calls.find(([url, init]) => url === `/api/v1${path}` && init?.method === method);
  return call && JSON.parse(call[1].body);
};
const button = (w: ReturnType<typeof mount>, text: string) => w.findAll('button').find((b) => b.text() === text)!;

it('先测试再添加，添加后列出内容，并能对一条发起会诊', async () => {
  const w = mount(RssPanel);
  await flushPromises();
  await button(w, '添加信息源').trigger('click');
  await button(w, '美联储公告').trigger('click');
  await flushPromises();
  expect(w.text()).toContain('共 12 条，其中 1 条符合条件');
  expect(button(w, '添加').attributes('disabled')).toBeDefined(); // no keyword yet
  await w.get('[aria-label="关键词"]').setValue('加息，inflation, 加息');
  await w.get('[aria-label="关联股票代码"]').setValue('NVDA');
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(sent('/rss/sources')).toEqual({
    url: 'https://fed.example/f', name: '美联储公告', mode: 'keywords', keywords: ['加息', 'inflation'], symbols: ['NVDA'], push: false,
  });
  expect(w.find('form').exists()).toBe(false);
  expect(w.get('[data-testid="rss-source"]').text()).toContain('追踪中');
  await button(w, '发起会诊').trigger('click');
  expect(requested.value).toEqual({ event: { event_id: 'evt_rss_1' }, title: '宣布加息' });
});

it('链接读不了时说明原因，检查失败后显示状态', async () => {
  answers['POST /rss/preview'] = () => Response.json({ detail: '这个链接不是 RSS 或 Atom' }, { status: 400 });
  sources = [source];
  const w = mount(RssPanel);
  await flushPromises();
  await button(w, '添加信息源').trigger('click');
  await w.get('[aria-label="RSS 链接"]').setValue('https://x.example');
  await button(w, '测试链接').trigger('click');
  await flushPromises();
  expect(w.get('[role="alert"]').text()).toContain('不是 RSS 或 Atom');
  await button(w, '取消').trigger('click');

  answers['POST /rss/sources/s1/check'] = () => Response.json({ detail: '网站响应太慢' }, { status: 502 });
  sources = [{ ...source, last_error: '网站响应太慢' }];
  await button(w, '立即检查').trigger('click');
  await flushPromises();
  expect(w.get('[data-testid="rss-source"]').text()).toContain('读取失败');
});

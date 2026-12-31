import { flushPromises, mount } from '@vue/test-utils';
import { beforeEach, expect, it, vi } from 'vitest';
import { requested } from '../../src/utils/risk';

const apiFetch = vi.fn();
vi.mock('../../src/utils/api', () => ({ API_BASE: 'http://api', apiFetch: (...args: unknown[]) => apiFetch(...args) }));
import ImportDialog from '../../src/components/risk/ImportDialog.vue';
import MessageToast from '../../src/components/MessageToast.vue';
import { due, loadMessages, markSeen, messages } from '../../src/utils/inbox';
import { askPush } from '../../src/utils/push';

const source = {
  id: 's1', kind: 'feed', name: '美联储', url: 'https://fed.example/f', mode: 'keywords', keywords: ['加息'], symbols: ['NVDA'],
  push: false, remind: true, paused: false, last_checked_at: '2026-12-30T10:00:00+08:00', last_ok_at: '2026-12-30T10:00:00+08:00', last_error: null,
};
const row = { title: '宣布加息', summary: '', url: '', published_at: '2026-12-30T09:00:00+08:00', matched: true, words: ['加息'] };
const message = { ...row, source: '美联储', source_id: 's1', remind: true, alert_id: null as string | null, event: { event_id: 'evt_rss_1' } };
let sources: unknown[], items: unknown[];
let answers: Record<string, () => Response>;

beforeEach(() => {
  HTMLDialogElement.prototype.showModal = vi.fn();
  HTMLDialogElement.prototype.close = vi.fn();
  sources = [];
  items = [];
  requested.value = null;
  askPush.value = false;
  answers = {
    'GET /rss/sources': () => Response.json({ sources, suggested: [{ name_zh: '美联储公告', name_en: 'Fed', url: 'https://fed.example/f' }] }),
    'GET /rss/received': () => Response.json({ items }),
    'GET /push/status': () => Response.json({ channels: { feishu: false, wecom: false, email: false, ilink: false }, ilink: { owner_count: 0 } }),
    'POST /rss/preview': () => Response.json({ title: 'FRB', total: 12, matched: 1, items: [row] }),
    'POST /rss/sources': () => Response.json({ source }),
    'POST /rss/inboxes': () => Response.json({ source: { ...source, kind: 'inbox', name: '内部风控' }, key: 'k'.repeat(43) }),
  };
  apiFetch.mockReset().mockImplementation(async (url: string, init?: RequestInit) =>
    answers[`${init?.method ?? 'GET'} ${url.replace('http://api/api/v1', '')}`]!());
});
const sent = (path: string, method = 'POST') => {
  const call = apiFetch.mock.calls.find(([url, init]) => url === `http://api/api/v1${path}` && init?.method === method);
  return call && JSON.parse(call[1].body);
};
const button = (w: ReturnType<typeof mount>, text: string) => w.findAll('button').find((b) => b.text().startsWith(text))!;

it('接入订阅：测试、设好条件和提醒，没连推送时带去设置', async () => {
  const w = mount(ImportDialog);
  await flushPromises();
  await button(w, '订阅链接').trigger('click');
  await button(w, '美联储公告').trigger('click');
  await flushPromises();
  expect(w.text()).toContain('共 12 条，其中 1 条符合条件');
  await w.get('[aria-label="关键词"]').setValue('加息，inflation, 加息');
  await w.findAll('.tick input')[1]!.setValue(true);
  await flushPromises();
  await button(w, '去连接').trigger('click');
  expect(askPush.value).toBe(true);
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(sent('/rss/sources')).toEqual({
    url: 'https://fed.example/f', name: '美联储公告', mode: 'keywords', keywords: ['加息', 'inflation'], symbols: [], push: true, remind: true,
  });
  expect(w.text()).toContain('每 10 分钟检查一次');
  w.unmount();
});

it('内部系统：生成专用地址，等第一条消息到达', async () => {
  const w = mount(ImportDialog);
  await flushPromises();
  await button(w, '公司内部系统').trigger('click');
  await w.get('[aria-label="名称"]').setValue('内部风控');
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(w.get('code').text()).toBe(`http://api/api/v1/inbox/${'k'.repeat(43)}`);
  expect(w.text()).toContain('等待第一条消息');
  items = [message];
  await loadMessages();
  await flushPromises();
  expect(w.text()).toContain('已收到：宣布加息');
  w.unmount();
});

it('已接入的来源在同一个窗口里查看，能对一条发起会诊；检查失败显示原因', async () => {
  sources = [source];
  items = [message];
  answers['POST /rss/sources/s1/check'] = () => Response.json({ detail: '网站响应太慢' }, { status: 502 });
  const w = mount(ImportDialog);
  await flushPromises();
  await w.get('[data-testid="source"]').trigger('click');
  await flushPromises();
  await button(w, '立即检查').trigger('click');
  await flushPromises();
  expect(w.get('[role="alert"]').text()).toContain('网站响应太慢');
  await button(w, '发起会诊').trigger('click');
  expect(requested.value).toEqual({ event: { event_id: 'evt_rss_1' }, title: '宣布加息' });
  w.unmount();
});

it('只提醒新的、命中条件的、来源开了提醒的消息', async () => {
  markSeen();
  items = [
    { ...message, alert_id: 'a1', event: { event_id: 'new' } },
    { ...message, event: { event_id: 'no-alert' } },
    { ...message, alert_id: 'a2', remind: false, event: { event_id: 'muted' } },
  ];
  const w = mount(MessageToast);
  await flushPromises();
  expect(messages.value).toHaveLength(3);
  expect(due.value.map((m) => m.event.event_id)).toEqual(['new']);
  await button(w, '知道了').trigger('click');
  expect(w.find('.toast').exists()).toBe(false);
  w.unmount();
});

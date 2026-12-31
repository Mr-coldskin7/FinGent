import { flushPromises, mount } from '@vue/test-utils';
import { beforeEach, expect, it, vi } from 'vitest';
import HoldingsPanel from '../../src/components/HoldingsPanel.vue';
import LoginPage from '../../src/components/LoginPage.vue';
import { user } from '../../src/utils/account';
import { SESSION_KEY } from '../../src/utils/api';
import HoldingDialog from '../../src/components/HoldingDialog.vue';
import { readNumber } from '../../src/utils/holdings';

const json = (b: unknown, status = 200) => new Response(JSON.stringify(b), { status });
type Reply = (url: string, init: RequestInit) => Response;
function server(reply: Reply) {
  const sent: { url: string; method: string; body: any; headers: Headers }[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    sent.push({ url, method: init.method ?? 'GET', body: init.body ? JSON.parse(String(init.body)) : null, headers: new Headers(init.headers) });
    return reply(url, init);
  }));
  return sent;
}

beforeEach(() => {
  localStorage.clear();
  user.value = null;
});

it('注册时带上旧编号，之后的请求带会话', async () => {
  localStorage.setItem('fingent_user_id', 'user_old');
  const sent = server((url) => (url.endsWith('/me') ? json({ required: true, user: null }) : json({ token: 'tok', user: { id: 'acct_1', username: '小明' } })));
  const w = mount(LoginPage);
  await flushPromises();
  await w.findAll('button').find((b) => b.text() === '没有账号，去注册')!.trigger('click');
  await w.get('input[autocomplete=username]').setValue(' 小明 ');
  await w.get('input[type=password]').setValue('correct horse');
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(sent[1]!.url).toMatch(/auth\/register$/);
  expect(sent[1]!.body).toEqual({ username: '小明', password: 'correct horse', previous_user_id: 'user_old' });
  expect(user.value?.id).toBe('acct_1');
  expect([localStorage.getItem(SESSION_KEY), localStorage.getItem('fingent_user_id')]).toEqual(['tok', null]);
});

it('密码不对时说明原因；服务器要访问令牌时出现输入框', async () => {
  server((url) => (url.endsWith('/me') ? json({ required: true, user: null }) : json({ detail: '用户名或密码不对' }, 400)));
  const w = mount(LoginPage);
  await flushPromises();
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(w.get('.fault').text()).toBe('用户名或密码不对');
  expect(w.text()).not.toContain('服务器访问令牌');

  server(() => json({ error: '需要有效的 API 访问令牌', code: 'unauthorized' }, 401));
  const locked = mount(LoginPage);
  await flushPromises();
  expect(locked.text()).toContain('服务器访问令牌');
});

const rows = [
  { symbol: 'NVDA', name: '英伟达', shares: 30, price: 140, change_pct: -1.2, currency: 'USD', value: 4200, weight: 1, agent_sees: true },
  { symbol: '0700.HK', name: '腾讯控股', shares: null, price: null, change_pct: null, currency: 'HKD', value: null, weight: null, agent_sees: false },
];
const item = (id: string, symbol: string, risk: boolean) => ({
  id, kind: 'news', symbols: [symbol], title: `消息 ${id}`, url: `https://n/${id}`, published_at: '2026-12-29T10:00:00+08:00', risk, event: { event_id: id },
});

it('显示持仓和关注，消息可以筛选并发起会诊', async () => {
  server((url) => (url.includes('/news') ? json({ items: [item('a', 'NVDA', true), item('b', '0700.HK', false)], failed: ['0700.HK'] }) : json({ holdings: rows })));
  const w = mount(HoldingsPanel);
  await flushPromises();
  expect(w.get('tbody tr .move').classes()).toContain('down');
  expect(w.findAll('tbody tr')[1]!.text()).toContain('无');
  expect(w.get('tbody tr').text()).toContain('US$4,200.00');
  expect(w.findAll('.knows').map((k) => k.text())).toEqual(['知道', '不知道']);
  expect(w.text()).toContain('没有取全：腾讯控股');
  expect(w.findAll('li')).toHaveLength(2);
  await w.get('.filters .tick input').setValue(true);
  expect(w.findAll('li').map((l) => l.get('a').text())).toEqual(['消息 a']);
  await w.get('li button').trigger('click');
  expect(w.emitted('consult')![0]).toEqual([{ event_id: 'a' }, '消息 a']);
  w.unmount();
});

it('弹窗：查到股票后按金额填，换算成股数，默认不让 Agent 知道', async () => {
  vi.useFakeTimers();
  const sent = server((url) => (url.includes('/lookup') ? json({ symbol: '0700.HK', name: '腾讯控股', price: 400, currency: 'HKD' }) : json({ symbol: '0700.HK' })));
  const w = mount(HoldingDialog, { attachTo: document.body });
  const submit = w.get('button[type=submit]');
  expect(submit.attributes('disabled')).toBeDefined();
  await w.get('input.field').setValue('腾讯');
  await vi.advanceTimersByTimeAsync(500);
  vi.useRealTimers();
  await flushPromises();
  expect(w.get('.found').text()).toContain('HK$400.00');
  await w.get('input[value=amount]').setValue(true);
  await w.get('input[inputmode=decimal]').setValue('8,000');
  expect(w.text()).toContain('按现价约 20 股');
  expect(w.text()).toContain('不会发给模型');
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(sent[sent.length - 1]!.body).toEqual({ query: '0700.HK', amount: 8000, agent_sees: false });
  expect(w.emitted('saved')).toHaveLength(1);
  w.unmount();
});

it('修改：带出原来的股数；保存失败时说明原因并保留弹窗', async () => {
  server((url) => (url.includes('/lookup') ? json({ symbol: 'NVDA', name: '英伟达', price: 140, currency: 'USD' }) : json({ detail: '最多添加 50 只股票' }, 400)));
  const w = mount(HoldingDialog, { props: { row: rows[0] as any }, attachTo: document.body });
  await flushPromises();
  expect(w.get<HTMLInputElement>('input[inputmode=decimal]').element.value).toBe('30');
  expect(w.get<HTMLInputElement>('.tick input').element.checked).toBe(true);
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(w.get('[role=alert]').text()).toBe('最多添加 50 只股票');
  expect(w.emitted('saved')).toBeUndefined();
  w.unmount();
});

it('数字的写法', () => {
  expect(['', '30', '1,200.5', '0', '-3', 'abc'].map(readNumber)).toEqual([undefined, 30, 1200.5, undefined, undefined, undefined]);
});

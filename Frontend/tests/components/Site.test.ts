import { flushPromises, mount } from '@vue/test-utils';
import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { nextTick } from 'vue';
import LiveDemo from '../../src/site/LiveDemo.vue';
import Site from '../../src/site/Site.vue';
import { FEATURES, PAGES } from '../../src/site/content';
import { readSkill, readView } from '../../src/site/live/consult';
import { measure, toCode } from '../../src/site/live/market';
import { PROVIDERS } from '../../src/site/live/model';
import { lang } from '../../src/utils/i18n';

const KEY = 'sk-visitor-secret';
let sent: { url: string; init: RequestInit }[] = [];
let modelAnswer: () => Response;
const sse = (...parts: string[]) =>
  new Response(parts.map((p) => `data: ${JSON.stringify({ choices: [{ delta: { content: p } }] })}\n\n`).join('') + 'data: [DONE]\n\n');

beforeEach(() => {
  sent = [];
  modelAnswer = () => sse('价格在均线', '上方。\nVIEW: up');
  const f = Array(60).fill('0');
  Object.assign(f, { 1: 'Nvidia', 2: 'NVDA.OQ', 3: '140', 32: '-1.2', 39: '28', 45: '33000', 46: 'Nvidia Corp' });
  const day = Array.from({ length: 300 }, (_, i) => [`d${i}`, '1', String(100 + Math.sin(i) * 5), '1', '1', '1000']);
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit = {}) => {
    sent.push({ url, init });
    if (url.includes('qt.gtimg')) return new Response(`v_usNVDA="${f.join('~')}";`);
    if (url.includes('ifzq')) return Response.json({ data: { 'usNVDA.OQ': { day } } });
    if (url.endsWith('/models')) return Response.json({ data: [{ id: 'other' }, { id: 'deepseek-v4-flash' }, { id: 'text-embedding' }] });
    return modelAnswer();
  }));
});
afterEach(() => {
  vi.unstubAllGlobals();
  lang.value = 'zh';
});

it('官网：两种语言都有截图，页内链接都有落点', async () => {
  const w = mount(Site, { attachTo: document.body });
  for (const l of ['zh', 'en'] as const) {
    lang.value = l;
    await nextTick();
    const shots = w.findAll('.feature img').map((i) => i.attributes('src'));
    expect(shots).toHaveLength(FEATURES.length);
    expect(shots.every((s) => s?.includes(`-${l}`))).toBe(true);
  }
  for (const a of w.findAll('a[href^="#"]:not([href^="#/"])')) expect(w.find(a.attributes('href')!).exists()).toBe(true);

  for (const p of PAGES) {
    location.hash = `#/${p.id}`;
    dispatchEvent(new Event('hashchange'));
    await nextTick();
    expect(w.get('.page h1').text()).toBe(p.name[1]);
  }
  location.hash = '';
  dispatchEvent(new Event('hashchange'));
  await nextTick();
  expect(w.find('.hero').exists()).toBe(true);
  w.unmount();
});

it('在线体验：角色同时回答再汇总，Key 只发给所选服务商，也不会存下来', async () => {
  const w = mount(LiveDemo);
  expect(w.get('[data-test=run]').attributes('disabled')).toBeDefined();
  await w.get('[data-test=key]').setValue(KEY);
  await flushPromises();
  await w.get('form').trigger('submit');
  await vi.waitFor(() => expect(w.findAll('.seat.sum .said')).toHaveLength(1));
  expect(w.findAll('.seat:not(.sum)')).toHaveLength(3);
  expect(w.get('.sum').text()).toContain('看多 3');
  expect(w.text()).not.toContain('VIEW');

  for (const { url, init } of sent) {
    const all = url + JSON.stringify(init);
    expect(all.includes(KEY)).toBe(url.startsWith('https://api.deepseek.com/'));
    expect(url + String(init.body ?? '')).not.toContain(KEY); // header only
  }
  expect(JSON.stringify({ ...localStorage }) + JSON.stringify({ ...sessionStorage }) + document.cookie + location.href).not.toContain(KEY);
  expect(w.html()).not.toContain(KEY);

  await w.findAll('select')[0]!.findAll('option')[1]!.setValue(); // another provider: the key is dropped
  expect((w.get('[data-test=key]').element as HTMLInputElement).value).toBe('');
});

it('在线体验：Key 被拒绝时说明原因，服务商回显的 Key 会被遮住', async () => {
  const w = mount(LiveDemo);
  await w.get('[data-test=key]').setValue(KEY);
  modelAnswer = () => Response.json({ error: { message: `no credit for ${KEY}` } }, { status: 402 });
  await flushPromises();
  await w.get('form').trigger('submit');
  await vi.waitFor(() => expect(w.findAll('.seat .fault')).toHaveLength(3));
  expect(w.text()).toContain('额度不足');
  expect(w.text()).not.toContain(KEY);
  expect(w.find('.sum').exists()).toBe(false);
});

it('在线体验：有免费体验时默认用它，不带 Key，也不直接发提示词', async () => {
  vi.stubEnv('VITE_FREE_API', 'https://free.example');
  vi.resetModules();
  const w = mount((await import('../../src/site/LiveDemo.vue')).default);
  expect(w.find('[data-test=key]').exists()).toBe(false);
  await w.get('form').trigger('submit');
  await vi.waitFor(() => expect(w.findAll('.seat.sum .said')).toHaveLength(1));
  const asks = sent.filter((s) => s.url === 'https://free.example/ask');
  expect(asks).toHaveLength(4);
  expect(JSON.stringify(asks)).not.toMatch(/Authorization|messages/);

  modelAnswer = () => Response.json({ error: 'mine' }, { status: 429 });
  await w.get('form').trigger('submit');
  await vi.waitFor(() => expect(w.text()).toContain('你今天的免费次数用完了'));
  vi.unstubAllEnvs();
});

it('页面的安全策略正好允许这些服务商，且不允许外部脚本', () => {
  const html = readFileSync('site.html', 'utf8');
  const allowed = /connect-src ([^;"]+)/.exec(html)![1]!.split(' ').filter((x) => x.startsWith('https')).sort();
  expect(allowed).toEqual([...PROVIDERS.map((p) => new URL(p.base).origin), 'https://qt.gtimg.cn', 'https://web.ifzq.gtimg.cn'].sort());
  expect(html).toContain("script-src 'self';");
});

it('代码、指标、结论行和 skill 的解析', () => {
  expect(['nvda', 'BRK-B', '700', '0700.HK', '600519', '000001.SZ', '你好'].map(toCode)).toEqual(['usNVDA', 'usBRK.B', 'hk00700', 'hk00700', 'sh600519', 'sz000001', null]);
  const m = measure([...Array(30).fill(100), 120, 90], Array(32).fill(10));
  expect(m.maxDrawdown).toBeCloseTo(0.25);
  expect(m.change20).toBeCloseTo(-0.1);
  expect(m.volumeRatio20).toBe(1);
  expect(readView('结论。\nVI').text).toBe('结论。');
  expect(readView('ok\n**VIEW: Down**')).toEqual({ text: 'ok', view: 'down' });
  expect(readSkill('---\nname: trend\n---\n只看趋势')).toEqual({ name: 'trend', brief: '只看趋势' });
  expect(readSkill('只看趋势').brief).toBe('只看趋势');
});

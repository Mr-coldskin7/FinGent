import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { nextTick } from 'vue';
import Site from '../../src/site/Site.vue';
import seed from '../../src/site/monitor-seed.json';
import { lang } from '../../src/utils/i18n';

enableAutoUnmount(afterEach);
const alert = (title: string, region: string, event_type: string, risk_level = 'HIGH') => ({
  ...seed.alerts[0]!, alert_id: title, title, region, event_type, risk_level,
  is_simulated: event_type === 'suspicious_transaction', sentiment: 'bearish', llm_reason: 'review reason',
});
const snapshot = {
  ...seed, is_fallback_replay: false, summary: { ...seed.summary, sources_ok: 8, total_alerts: 5 },
  sources: seed.sources.map((s, i) => ({ ...s, latency_ms: 125, status: i < 8 ? 'ok' : i === 8 ? 'down' : 'degraded' })),
  alerts: [
    alert('HK filing', 'HK', 'filing_event'), alert('HK news', 'HK', 'news_event'),
    alert('HK filing B', 'HK', 'filing_event', 'LOW'), alert('BTC', 'CRYPTO', 'crypto_event'),
    alert('Demo', 'CRYPTO', 'suspicious_transaction', 'MEDIUM'),
  ],
};
const request = vi.fn();
beforeEach(() => {
  location.hash = '#/monitor';
  lang.value = 'zh';
  vi.stubGlobal('fetch', request.mockReset().mockImplementation(async () => Response.json(snapshot)));
});
afterEach(() => {
  location.hash = '';
  lang.value = 'zh';
  vi.unstubAllGlobals();
});

it('enters through the homepage, shows source health, paths and the three timestamps', async () => {
  location.hash = '';
  const w = mount(Site);
  location.hash = w.get('#meet a[href="#/monitor"]').attributes('href')!;
  dispatchEvent(new Event('hashchange'));
  await flushPromises();
  expect(request).toHaveBeenCalledWith('./monitor.json', { cache: 'no-store' });
  expect(w.get('.page h1').text()).toBe('风险指挥中心');
  expect(w.get('.risk [aria-selected=true]').text()).toBe('实时监控');
  expect(w.get('.patrol').text()).toContain('上次巡检时间');
  expect(w.get('.monitor .heading').text()).toContain('正常 8 / 总计 10');
  expect(w.findAll('.sources .ok')).toHaveLength(8);
  expect(w.get('.sources').text()).toContain('125 ms');
  expect(w.findAll('.alert')).toHaveLength(5);
  const a = w.get('.alert');
  expect(a.findAll('time')).toHaveLength(3);
  expect(a.get('.times').text()).toMatch(/发布.*发现.*15 s.*推送.*试运行/);
  expect(a.text()).toContain('TSM → NVDA → 北美科技成长组合');
  expect(a.text()).toContain('review reason');
  expect(a.text()).toContain('利空');
  expect(a.get('.source').attributes('target')).toBe('_blank');
  expect(w.get('.sim').text()).toBe('模拟数据');
  lang.value = 'en';
  await nextTick();
  expect(w.get('.patrol').text()).toContain('Last patrol');
  expect(w.get('.sim').text()).toBe('Simulated');
  expect(w.get('.sources').text()).toContain('Yahoo Finance');
  expect(w.get('.alert .times').text()).toMatch(/Published.*Detected.*Pushed/);
  lang.value = 'zh';
  await nextTick();
  expect(w.get('.sources').text()).toContain('雅虎行情');
});

it('combines filters and exposes only event options present beyond the base types', async () => {
  const w = mount(Site);
  await flushPromises();
  const titles = () => w.findAll('.alert h3').map(h => h.text());
  const select = (name: string, value: string) => w.get('select[name=' + name + ']').setValue(value);
  await select('region', 'HK');
  expect(titles()).toEqual(['HK filing', 'HK news', 'HK filing B']);
  await select('event', 'filing_event');
  expect(titles()).toEqual(['HK filing', 'HK filing B']);
  await select('level', 'HIGH');
  expect(titles()).toEqual(['HK filing']);
  await select('region', 'CRYPTO');
  expect(titles()).toEqual([]);
  await select('event', 'crypto_event');
  expect(titles()).toEqual(['BTC']);
  await select('level', '');
  await select('event', 'suspicious_transaction');
  expect(titles()).toEqual(['Demo']);
  expect(w.find('.alert .sim').exists()).toBe(true);
});

it.each(['network', 'sse', 'schema', 'alerts'])('falls back on %s and retries with a cache buster', async (failure) => {
  if (failure === 'network') request.mockRejectedValueOnce(new Error());
  else if (failure === 'sse') request.mockResolvedValueOnce(new Response('data: [DONE]\n\n'));
  else request.mockResolvedValueOnce(Response.json(failure === 'schema' ? { ...snapshot, schema_version: '2.0' } : { ...snapshot, alerts: {} }));
  const w = mount(Site);
  await flushPromises();
  expect(w.get('.notice').text()).toContain('内置历史巡检快照');
  expect(w.get('.alert').text()).toContain('TSM');
  expect(w.find('option[value="crypto_event"]').exists()).toBe(false);
  request.mockResolvedValueOnce(Response.json({ ...snapshot, summary: { ...snapshot.summary, total_alerts: 0 }, alerts: [] }));
  await w.get('.patrol button').trigger('click');
  await flushPromises();
  expect(request).toHaveBeenLastCalledWith(expect.stringMatching(/^\.\/monitor\.json\?t=\d+$/), { cache: 'no-store' });
  expect(w.find('.notice').exists()).toBe(false);
  expect(w.get('.empty a').attributes('href')).toBe('./replay/');
});

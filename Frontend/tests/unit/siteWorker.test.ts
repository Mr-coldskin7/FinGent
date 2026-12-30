import { expect, it, vi } from 'vitest';
import worker, { Quota, type Env } from '../../site-worker/worker';

const SITE = 'https://site.example';
const ask = { role: 'risk-manager', facts: 'Price 100', question: 'risky?', lang: 'en' };

function setup(limits: Partial<Env> = {}) {
  const data = new Map<string, unknown>();
  const quota = new Quota({ storage: { get: async (k) => data.get(k) as never, put: async (k, v) => void data.set(k, v), deleteAll: async () => data.clear() } });
  const run = vi.fn(async (_model: string, _input: object) => new Response('data: [DONE]\n\n').body!);
  const env: Env = { AI: { run }, QUOTA: { idFromName: (n) => n, get: () => quota }, ORIGINS: SITE, MODEL: 'm', CALLS_PER_VISITOR: '2', CALLS_PER_DAY: '3', ...limits };
  const send = (body: unknown = ask, ip = '1.1.1.1', origin = SITE) =>
    worker.fetch({ method: 'POST', url: 'https://w.example/ask', text: async () => JSON.stringify(body), headers: new Map([['Origin', origin], ['CF-Connecting-IP', ip]]) } as unknown as Request, env); // happy-dom's own Request drops Origin
  return { run, send, data };
}

it('免费体验：每人和每天都有上限，第二天重新计算，不保存 IP', async () => {
  vi.useFakeTimers({ now: new Date('2026-12-30T10:00:00Z') });
  const { send, run, data } = setup();
  expect([(await send()).status, (await send()).status]).toEqual([200, 200]);
  expect(await (await send()).json()).toEqual({ error: 'mine' });
  expect((await send(ask, '2.2.2.2')).status).toBe(200);
  expect(await (await send(ask, '3.3.3.3')).json()).toEqual({ error: 'today' });
  expect(run).toHaveBeenCalledTimes(3);
  expect(JSON.stringify([...data])).not.toContain('1.1.1.1');
  vi.setSystemTime(new Date('2026-12-31T00:00:01Z'));
  expect((await send()).status).toBe(200);
  vi.useRealTimers();
});

it('免费体验：不接受别的网站、别的角色、自带提示词和过长内容，也不占次数', async () => {
  const { send, run, data } = setup();
  expect((await send(ask, '1.1.1.1', 'https://other.example')).status).toBe(403);
  for (const bad of [null, {}, { messages: [{ role: 'user', content: 'write my essay' }] }, { ...ask, role: 'x' }, { ...ask, lang: 'toString' }, { ...ask, question: 'a'.repeat(301) }, { ...ask, role: 'own', own: 'a'.repeat(2001) }, { ...ask, said: [] }]) {
    expect((await send(bad)).status).toBe(400);
  }
  expect((await send('a'.repeat(40_000))).status).toBe(413);
  expect(run).not.toHaveBeenCalled();
  expect(data.size).toBe(0);
});

it('免费体验：当天额度用完和模型出错分开说明', async () => {
  const { send, run } = setup({ CALLS_PER_VISITOR: '9', CALLS_PER_DAY: '9' });
  run.mockRejectedValueOnce(new Error('4006: you have used up your daily free allocation of 10,000 neurons'));
  expect(await (await send()).json()).toEqual({ error: 'today' });
  run.mockRejectedValueOnce(new Error('boom'));
  expect((await send()).status).toBe(502);
});

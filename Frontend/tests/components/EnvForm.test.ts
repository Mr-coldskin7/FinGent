import { flushPromises, mount } from '@vue/test-utils';
import { expect, it, vi } from 'vitest';
import EnvForm from '../../src/components/settings/EnvForm.vue';
import type { EnvField } from '../../src/utils/envFields';
import { getApiToken } from '../../src/utils/api';

const field = (f: Partial<EnvField>): EnvField => ({ key: '', group: 'server', kind: 'text', set: false, restart: false, default: '', value: '', ...f });
const show = (fields: EnvField[], group = 'server') => {
  const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify({ fields, restart: [] })));
  vi.stubGlobal('fetch', fetchMock);
  const w = mount(EnvForm, { props: { group, fields, presets: { A: { base_url: 'https://a/v1', model_name: 'a1' } }, roles: ['morefit', 'risk-manager'] } });
  const sent = () => JSON.parse(fetchMock.mock.calls[0]![1]!.body as string).values;
  return { w, sent };
};

it('只提交改过的项；换令牌后浏览器跟着换', async () => {
  const { w, sent } = show([
    field({ key: 'API_PORT', kind: 'int', value: '8000', default: '8000', restart: true }),
    field({ key: 'FINGENT_API_TOKEN', kind: 'secret', set: true, value: undefined, default: undefined }),
  ]);
  expect(w.get('button[type=submit]').attributes('disabled')).toBeDefined();
  await w.get('#FINGENT_API_TOKEN').setValue('0123456789abcdef');
  await w.get('form').trigger('submit');
  await flushPromises();
  expect(sent()).toEqual({ FINGENT_API_TOKEN: '0123456789abcdef' });
  expect(getApiToken()).toBe('0123456789abcdef');
});

it('清除密钥发送 null，角色名单用勾选修改', async () => {
  const { w, sent } = show([
    field({ key: 'FMP_API_KEY', kind: 'secret', set: true, value: undefined }),
    field({ key: 'FINGENT_RISK_PANEL', value: 'morefit', default: 'morefit' }),
  ]);
  await w.get('[data-key=FMP_API_KEY] button').trigger('click');
  await w.findAll('[data-key=FINGENT_RISK_PANEL] input')[1]!.setValue(true);
  await w.get('form').trigger('submit');
  expect(sent()).toEqual({ FMP_API_KEY: null, FINGENT_RISK_PANEL: 'morefit,risk-manager' });
});

it('换服务商必须同时填 Key', async () => {
  const { w } = show([
    field({ key: 'QIANWEN_API_KEY', kind: 'secret', set: true, value: undefined }),
    field({ key: 'MODEL_BASE_URL', kind: 'url', value: 'https://b/v1' }),
    field({ key: 'MODEL_NAME', value: 'b1' }),
  ], 'model');
  await w.get('select').setValue('A');
  expect((w.get('#MODEL_NAME').element as HTMLInputElement).value).toBe('a1');
  expect(w.get('button[type=submit]').attributes('disabled')).toBeDefined();
  await w.get('#QIANWEN_API_KEY').setValue('k');
  expect(w.get('button[type=submit]').attributes('disabled')).toBeUndefined();
});

import { flushPromises, mount } from '@vue/test-utils';
import { afterEach, expect, it, vi } from 'vitest';
import ImportPanel from '../../src/components/risk/ImportPanel.vue';

afterEach(() => vi.unstubAllGlobals());
const seen = {
  kind: 'payments', count: 1, skipped: 1, errors: [{ line: 3, text: '“abc”不是数字' }], ignored_columns: ['网点'],
  columns: [{ name: 'payee', title: '收款方' }, { name: 'amount', title: '金额' }], sample: [{ payee: '甲公司', amount_hkd: 90000 }],
};

it('先显示检查结果，确认后才保存', async () => {
  const posts: string[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method !== 'POST') return Response.json({ files: [] });
    posts.push(url);
    return Response.json(url.includes('/preview') ? seen : { ...seen, new_alerts: 1 });
  }));
  const w = mount(ImportPanel, { props: { kind: 'payments' } });
  await flushPromises();
  await w.get('.drop').trigger('drop', { dataTransfer: { files: [new File(['x'], '付款.csv')] } });
  await flushPromises();
  expect(posts).toHaveLength(1);
  for (const text of ['可以导入 1 行', '第 3 行', '“abc”不是数字', '网点', '甲公司', '90000']) expect(w.text()).toContain(text);
  await w.findAll('button').find((b) => b.text() === '确认导入')!.trigger('click');
  await flushPromises();
  expect(posts).toHaveLength(2);
  expect(posts[1]).not.toContain('/preview');
  expect(w.text()).toContain('发现 1 条新预警');
  expect(w.emitted('changed')).toHaveLength(1);
});

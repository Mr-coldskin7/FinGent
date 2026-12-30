import { flushPromises, mount } from '@vue/test-utils';
import { afterEach, expect, it, vi } from 'vitest';
import { nextTick } from 'vue';
import EvalPage from '../../src/site/EvalPage.vue';
import Site from '../../src/site/Site.vue';
import seed from '../../src/site/eval-seed.json';
import { lang } from '../../src/utils/i18n';

afterEach(() => {
  lang.value = 'zh';
  vi.unstubAllGlobals();
  history.replaceState(null, '', '/');
});

it('官网评测页提供中英双语，新闻、时延与冻结历史分表显示', async () => {
  const fetchMock = vi.fn(async () => Response.json(seed));
  vi.stubGlobal('fetch', fetchMock);
  history.replaceState(null, '', '/#/eval');
  const w = mount(Site);
  await flushPromises();
  expect(fetchMock).toHaveBeenCalledWith('./eval-news.json', { cache: 'no-store' });
  expect(w.get('h1').text()).toBe('评测成绩');
  expect(w.findAll('.evaluation table')).toHaveLength(3);
  expect(w.find('.notice').exists()).toBe(false);
  for (const text of ['新闻降噪与相关性', '去重 + 本地 LLM', '待云端实测', 'C 单人草稿', '46.67%', '93.33%', 'N09',
    '发布至抓取', '900 秒', '飞书投递', '57.14%', '21.43%', 'B04', 'B07', 'B26', 'B15']) {
    expect(w.text()).toContain(text);
  }
  lang.value = 'en';
  await nextTick();
  expect(w.get('h1').text()).toBe('Evaluation');
  expect(w.text()).toContain('Discovery latency');
  expect(w.text()).toContain('Frozen historical benchmark');
  expect(w.get('.evaluation').text()).not.toMatch(/[一-鿿]/);
  w.unmount();
});

it.each(['sse', 'offline', 'malformed'])('官网请求失败时使用脱敏快照 %s', async kind => {
  vi.stubGlobal('fetch', async () => {
    if (kind === 'offline') throw new Error('offline');
    return kind === 'sse' ? new Response('data: [DONE]\n\n') : Response.json({ schema_version: 'news-v1' });
  });
  const w = mount(EvalPage);
  await flushPromises();
  expect(w.get('[role=status]').text()).toContain('内置评测快照');
  expect(w.text()).toContain('57.14%');
  w.unmount();
});

it('读取更新后的双人标注统计及云端模型结果', async () => {
  vi.stubGlobal('fetch', async () => Response.json({
    ...seed,
    meta: { ...seed.meta, label_mode: 'conservative_union', llm_status: 'live_cached', models: { llm_judge: 'fixture' } },
    agreement: { exact_agreement: 0.75, binary_agreement: 0.9, cohen_kappa: 0.72 },
    methods: { ...seed.methods, llm_judge: seed.methods.keyword_rule },
  }));
  const w = mount(EvalPage);
  await flushPromises();
  expect(w.text()).toContain('四级完全一致率 75.00%');
  expect(w.text()).toContain('预警一致率 90.00%');
  expect(w.text()).toContain('Cohen κ 0.72');
  expect(w.text()).toContain('fixture');
  expect(w.text()).not.toContain('待云端实测');
  w.unmount();
});

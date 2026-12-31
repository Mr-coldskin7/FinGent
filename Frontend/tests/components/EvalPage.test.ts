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
  expect(w.get('h1').text()).toBe('风险指挥中心');
  expect(w.get('.risk [aria-selected=true]').text()).toBe('评测成绩');
  expect(w.findAll('.evaluation table')).toHaveLength(3);
  expect(w.find('.notice').exists()).toBe(false);
  expect(seed.meta.label_mode).toBe('conservative_union');
  for (const text of ['新闻降噪与相关性', '去重 + 本地 LLM', '去重 + 云端 LLM', '双人较高等级 · 待仲裁',
    '四级完全一致率 85.00%', '预警一致率 95.00%', 'Cohen κ 0.857143', '46.67%', '93.33%', 'N09',
    '发布至抓取', '900 秒', '飞书投递', '57.14%', '21.43%', 'B04', 'B07', 'B26', 'B15']) {
    expect(w.text()).toContain(text);
  }
  expect(seed.meta.llm_status).toBe('live_cached');
  expect(seed.meta.models.llm_judge).toBe('qwen-max');
  const cloudRow = w.get('.evaluation table tbody tr:last-child');
  expect(cloudRow.get('th').text()).toContain(seed.meta.models.llm_judge);
  expect(cloudRow.findAll('td').map(cell => cell.text())).toEqual([
    '12', '0', '12', '5', '7', '0', '8', '46.67%', '0.00%', '41.67%', '100.00%',
  ]);
  expect(w.get('.finding').text()).toContain('云端模型命中 5 / 5');
  expect(w.text()).not.toContain('待云端实测');
  lang.value = 'en';
  await nextTick();
  expect(w.get('h1').text()).toBe('Risk centre');
  for (const text of ['Higher of two grades · pending review', 'Exact grade agreement 85.00%',
    'Binary agreement 95.00%', 'Cohen κ 0.857143']) {
    expect(w.get('.evaluation').text()).toContain(text);
  }
  expect(w.get('.finding').text()).toContain('Same number of false positives as keywords');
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

it('没有云端缓存时保留待实测提示与本地结果', async () => {
  vi.stubGlobal('fetch', async () => Response.json({
    ...seed,
    meta: { ...seed.meta, llm_status: 'pending_live_llm_run', models: { local_llm: seed.meta.models.local_llm } },
    methods: { keyword_rule: seed.methods.keyword_rule, local_llm: seed.methods.local_llm },
    analyzer_processing_ms: { ...seed.analyzer_processing_ms, llm_judge: null },
    cases: seed.cases.map(c => ({ ...c, levels: { keyword_rule: c.levels.keyword_rule, local_llm: c.levels.local_llm } })),
  }));
  const w = mount(EvalPage);
  await flushPromises();
  expect(w.find('.notice').exists()).toBe(false);
  expect(w.get('table').text()).toContain('待云端实测');
  expect(w.text()).toContain('本地模型命中');
  expect(w.text()).not.toContain('云端模型命中');
  lang.value = 'en';
  await nextTick();
  expect(w.text()).toContain('Cloud run pending');
  expect(w.text()).not.toMatch(/[一-鿿]/);
  w.unmount();
});

it('单人草稿等待 B 交表，不显示一致率数值', async () => {
  vi.stubGlobal('fetch', async () => Response.json({
    ...seed, meta: { ...seed.meta, label_mode: 'single_draft' }, agreement: null,
  }));
  const w = mount(EvalPage);
  await flushPromises();
  expect(w.get('.badge').text()).toContain('C 单人草稿');
  expect(w.text()).toContain('等待 B 独立交表');
  expect(w.text()).not.toContain('Cohen κ 0.857143');
  lang.value = 'en';
  await nextTick();
  expect(w.get('.badge').text()).toContain('C draft · awaiting review');
  expect(w.text()).toContain('await the independent B labels');
  expect(w.text()).not.toMatch(/[一-鿿]/);
  w.unmount();
});

it('读取仲裁等级、双人标注统计及云端模型结果', async () => {
  vi.stubGlobal('fetch', async () => Response.json({
    ...seed,
    meta: { ...seed.meta, label_mode: 'adjudicated', llm_status: 'live_cached', models: { llm_judge: 'fixture' } },
    agreement: { exact_agreement: 0.75, binary_agreement: 0.9, cohen_kappa: 0.72 },
    methods: { ...seed.methods, llm_judge: seed.methods.keyword_rule },
  }));
  const w = mount(EvalPage);
  await flushPromises();
  expect(w.get('.badge').text()).toBe('已导入仲裁等级');
  expect(w.text()).toContain('四级完全一致率 75.00%');
  expect(w.text()).toContain('预警一致率 90.00%');
  expect(w.text()).toContain('Cohen κ 0.72');
  expect(w.text()).toContain('fixture');
  expect(w.get('.finding').text()).toContain('云端模型命中 4 / 5');
  expect(w.get('.finding').text()).toContain('误报数与关键词相同');
  expect(w.text()).not.toContain('待云端实测');
  lang.value = 'en';
  await nextTick();
  expect(w.get('.badge').text()).toBe('Adjudicated labels');
  expect(w.get('.finding').text()).toContain('Cloud model hits 4 / 5');
  expect(w.text()).not.toMatch(/[一-鿿]/);
  w.unmount();
});

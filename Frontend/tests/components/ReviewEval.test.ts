import { mount } from '@vue/test-utils';
import { afterEach, expect, it } from 'vitest';
import data from '../../src/site/review-eval.json';
import ReviewEval from '../../src/site/ReviewEval.vue';
import { lang } from '../../src/utils/i18n';

afterEach(() => { lang.value = 'zh'; });

it('成绩表和逐件原文来自评测结果，不好的一面也写出来', async () => {
  const w = mount(ReviewEval);
  const ours = w.get('tr.ours').text();
  expect(ours).toContain(`${Math.round(data.rates.D.false_positive_rate * 100)}%`);
  expect(w.get('.highlights').text()).toContain('74% → 11%');
  expect(w.findAll('tbody tr')).toHaveLength(7);
  expect(w.text()).toContain('它找联系没有单个大模型全');
  expect(w.findAll('article')).toHaveLength(data.filings.filter((f) => f.held).length);
  expect(w.findAll('article a').every((a) => a.attributes('href')!.startsWith('https://www.sec.gov/'))).toBe(true);
  lang.value = 'en';
  await w.vm.$nextTick();
  expect(w.text()).not.toMatch(/[一-鿿]/);
});

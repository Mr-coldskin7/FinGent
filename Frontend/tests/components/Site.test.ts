import { mount } from '@vue/test-utils';
import { expect, it } from 'vitest';
import { nextTick } from 'vue';
import Site from '../../src/site/Site.vue';
import { FEATURES } from '../../src/site/content';
import { lang } from '../../src/utils/i18n';

it('官网：两种语言都有截图，页内链接都有落点，点角色显示它做什么', async () => {
  const w = mount(Site, { attachTo: document.body });
  for (const l of ['zh', 'en'] as const) {
    lang.value = l;
    await nextTick();
    const shots = w.findAll('.feature img').map((i) => i.attributes('src'));
    expect(shots).toHaveLength(FEATURES.length);
    expect(shots.every((s) => s?.includes(`-${l}`))).toBe(true);
    if (l === 'en') expect(w.get('main').text()).not.toMatch(/[一-鿿]/);
  }
  for (const a of w.findAll('a[href^="#"]')) expect(w.find(a.attributes('href')!).exists()).toBe(true);
  await w.findAll('.team button')[0]!.trigger('click');
  expect(w.get('.says').text()).toContain('inflation');
  expect(w.get('iframe').attributes('src')).toBe('replay/');
  w.unmount();
  lang.value = 'zh';
});

import { describe, expect, it } from 'vitest';
import { nextTick } from 'vue';
import { priceColors, trend } from '../../src/utils/theme';

describe('price colours', () => {
  it('default to blue and remember the choice', async () => {
    expect(document.documentElement.dataset.prices).toBe('blue');
    priceColors.value = 'red-up';
    await nextTick();
    expect(document.documentElement.dataset.prices).toBe('red-up');
    expect(localStorage.getItem('fingent.priceColors')).toBe('red-up');
    priceColors.value = 'blue';
  });
  it('leave flat and missing changes uncoloured', () => {
    expect([1, -1, 0, null, undefined].map(trend)).toEqual(['up', 'down', '', '', '']);
  });
});

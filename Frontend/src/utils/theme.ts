/** Dark/light theme, remembered in this browser. Canvas drawings redraw by watching `theme`. */
import { ref, watch } from 'vue';

export type Theme = 'dark' | 'light';
const KEY = 'fingent.theme';

export const theme = ref<Theme>(localStorage.getItem(KEY) === 'light' ? 'light' : 'dark');

// sync: the attribute must be on <html> before any canvas watcher reads the CSS variables
watch(
  theme,
  (t) => {
    document.documentElement.dataset.theme = t;
    localStorage.setItem(KEY, t);
  },
  { immediate: true, flush: 'sync' },
);

/** Colours for rising and falling prices. The values are in style.css. */
export const PRICE_COLORS = ['blue', 'green-up', 'red-up'] as const;
export type PriceColors = (typeof PRICE_COLORS)[number];
const PRICE_KEY = 'fingent.priceColors';
const savedColors = localStorage.getItem(PRICE_KEY) as PriceColors;

export const priceColors = ref<PriceColors>(PRICE_COLORS.includes(savedColors) ? savedColors : 'blue');
watch(
  priceColors,
  (c) => {
    document.documentElement.dataset.prices = c;
    localStorage.setItem(PRICE_KEY, c);
  },
  { immediate: true, flush: 'sync' },
);
/** Class for a price change: rising, falling, or none when flat or unknown. */
export const trend = (n: number | null | undefined): 'up' | 'down' | '' => (!n ? '' : n > 0 ? 'up' : 'down');

export const toggleTheme = (): void => {
  theme.value = theme.value === 'dark' ? 'light' : 'dark';
};
export const cssVar = (name: string): string =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

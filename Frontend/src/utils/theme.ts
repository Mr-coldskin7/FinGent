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

export const toggleTheme = (): void => {
  theme.value = theme.value === 'dark' ? 'light' : 'dark';
};
export const cssVar = (name: string): string =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

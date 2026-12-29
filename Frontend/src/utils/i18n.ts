/**
 * 中英文切换。中文原文就是 key：`tx('…', n)`；没有英文时显示中文。
 * 后端按固定句式写的中文用 `tr()` 翻译。
 */
import { ref, watch } from 'vue';
import { EN } from './en';
import { PATTERNS } from './enPatterns';

export type Lang = 'zh' | 'en';
const KEY = 'fingent.lang';

export const lang = ref<Lang>(localStorage.getItem(KEY) === 'en' ? 'en' : 'zh');
watch(
  lang,
  (l) => {
    document.documentElement.lang = l === 'en' ? 'en' : 'zh-CN';
    localStorage.setItem(KEY, l);
  },
  { immediate: true, flush: 'sync' },
);

export function tx(text: string, ...args: unknown[]): string {
  const out = lang.value === 'en' ? EN[text] ?? text : text;
  return args.length ? out.replace(/\{(\d)\}/g, (all, i: string) => (args[+i] === undefined ? all : String(args[+i]))) : out;
}

/** 后端给的文字：先查词典，再按句式匹配，都没有就原样显示。 */
export function tr(text: string | null | undefined): string {
  if (!text || lang.value !== 'en' || !/[一-鿿]/.test(text)) return text ?? '';
  if (EN[text]) return EN[text]!;
  for (const [pattern, out] of PATTERNS) {
    const m = pattern.exec(text);
    if (m) return out.replace(/\$(\d)/g, (_, i: string) => tr(m[+i] ?? ''));
  }
  return text;
}

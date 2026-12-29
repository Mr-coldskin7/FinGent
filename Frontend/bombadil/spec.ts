// Bombadil property spec for the FinGent UI. Run against the fake backend
// (`npm run test:explore`), so every request is deterministic and offline.
import { always, eventually, extract, now } from '@antithesishq/bombadil';
import { actions, registerCustomAction, weighted } from '@antithesishq/bombadil/browser';
import { clicks, inputs, reload, scroll, waitOnce } from '@antithesishq/bombadil/browser/defaults/actions';

// Default properties: uncaught exceptions, unhandled rejections, console errors, HTTP 4xx/5xx.
export * from '@antithesishq/bombadil/browser/defaults/properties';

// ── extractors ──────────────────────────────────────────────────────
const bodyText = extract((s) => s.document.body?.innerText ?? '');
const loading = extract((s) => s.document.querySelector('.loading-message') !== null);
const xssFired = extract((s) => (s.window as any).__fingent_xss !== undefined);
const voteTags = extract((s) =>
  [...s.document.querySelectorAll('.vote-tag, .final-vote-card')].map((el) => el.className),
);
const finalVoteLabels = extract((s) =>
  [...s.document.querySelectorAll('.final-vote-value')].map((el) => (el.textContent ?? '').trim()),
);

// ── properties ──────────────────────────────────────────────────────
// Low-level errors must be translated (utils/errors.ts) before reaching the user.
const RAW_ERRORS = ['Failed to fetch', 'NetworkError', 'Traceback', '[object Object]', 'Internal Server Error'];
export const noRawErrorsShown = always(() => !RAW_ERRORS.some((e) => bodyText.current.includes(e)));

// Model output and search results are untrusted: injected markup must never execute.
export const noInjectedScriptRuns = always(() => !xssFired.current);

// Every analysis eventually finishes (fake slow scenario sleeps 3s per model call).
export const loadingEventuallyEnds = always(
  now(() => loading.current).implies(eventually(() => !loading.current).within(60, 'seconds')),
);

// Vote badges only carry known votes; a final vote is never rendered as a raw enum.
const VOTES = ['STRONG_BUY', 'BUY', 'HOLD', 'REDUCE', 'SELL', 'STRONG_SELL'];
export const votesAreKnown = always(() =>
  voteTags.current.every((cls) => VOTES.some((v) => cls.split(/\s+/).includes(v))),
);
export const finalVotesAreLabelled = always(() =>
  finalVoteLabels.current.every((label) => !VOTES.includes(label)),
);

// ── actions ─────────────────────────────────────────────────────────
// Fake-backend scenarios (see devtools/fake/scenarios.py).
const SCENARIOS = [
  '你好',
  '半导体板块怎么样',
  '帮我分析一下',
  '英伟达值得买吗',
  '英伟达 减仓',
  '英伟达 降级',
  '英伟达 注入',
  '英伟达 引用',
  '英伟达 慢',
  '英伟达 报错',
  '<img src=x onerror=window.__fingent_xss=1>',
];

// Send the next scenario in round-robin order (counter survives reloads), so every
// scenario is covered regardless of how the explorer samples actions.
const askNext = registerCustomAction('askNext', async (document, window) => {
  if (!document.querySelector('textarea')) {
    const nav = [...document.querySelectorAll('button')].find((b) => b.textContent?.includes('智能对话'));
    nav?.click();
    await new Promise((r) => window.setTimeout(r, 100));
  }
  const box = document.querySelector<HTMLTextAreaElement>('textarea');
  if (!box || box.disabled) return;
  let i = 0;
  try {
    i = Number(window.localStorage.getItem('bombadil.scenario') ?? '0');
    window.localStorage.setItem('bombadil.scenario', String(i + 1));
  } catch {
    /* storage unavailable: always send the first scenario */
  }
  box.focus();
  box.value = SCENARIOS[i % SCENARIOS.length]!;
  box.dispatchEvent(new Event('input', { bubbles: true }));
  box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
});

export const fingentActions = weighted([
  [6, actions(() => [askNext()])],
  [6, clicks],
  [2, inputs],
  [1, scroll],
  [1, waitOnce],
  [1, reload],
]);

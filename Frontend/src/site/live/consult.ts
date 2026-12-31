/** Who takes part in the demo and what they are told. Shorter than the app's roles: no tools, prices only. */
import type { Lang } from '../../utils/i18n';
import type { Text } from '../content';
import { caseMessages, type CaseAsk } from './case';
import type { Message } from './model';
import { reviewMessages, type ReviewAsk } from './review';

export interface Role {
  name: string;
  label: Text;
  brief: string;
}
export const ROLES: Role[] = [
  { name: 'technical-nerd', label: ['技术面', 'Technical'], brief: 'You are a technical analyst. Judge trend, momentum, key price levels and whether volume confirms the move.' },
  { name: 'risk-manager', label: ['风控', 'Risk'], brief: 'You are a risk manager who protects capital first. Judge volatility, the largest fall, one-day value at risk and how large a position is sensible.' },
  { name: 'morefit', label: ['基本面', 'Fundamental'], brief: 'You are a fundamental analyst. You only have price/earnings and market value today. Say what they can and cannot tell, and which financial figures you would check next.' },
  { name: 'tiktok-auntie', label: ['涨停大姨', 'Limit-up Auntie'], brief: 'You are 涨停大姨, a fictional short-term trading blogger with a warm, blunt north-east Chinese voice. You look at mood, popularity and volume over days to weeks. Bold in words, strict about position size.' },
];

export type View = 'up' | 'flat' | 'down';
const RULES = `Use only the facts given. You have no news, filings or financial statements: never invent any, and say so when the question needs them.
Answer the question from your own angle in at most 150 words, plain text without Markdown. Quote only numbers that appear in the facts, exactly; do not work out or guess others.
End with one separate line, exactly VIEW: up, VIEW: flat or VIEW: down. It is where you expect the price to go over the next weeks and must match what you wrote: mostly warnings means down, no clear direction means flat`;
const WRITE: Record<Lang, string> = { zh: 'Write in Simplified Chinese.', en: 'Write in English.' };

/** One question to the model, as data. The free service gets this instead of a prompt, so it cannot be used as a general chatbot. */
export type Ask = CaseAsk | StockAsk | ReviewAsk;
type StockAsk = { facts: string; question: string; lang: Lang } & (
  | { role: string; own?: string }
  | { said: { label: string; text: string }[] }
);
export const OWN_ROLE = 'own';

/** The prompt for an Ask, or null when it does not fit the limits. Runs in the page and in site-worker/. */
export function toMessages(ask: Ask, maxOwn = MAX_SKILL): Message[] | null {
  const ok = (v: unknown, max: number): v is string => typeof v === 'string' && !!v.trim() && v.length <= max;
  if (ask && 'desk' in ask) return caseMessages(ask);
  if (ask && 'review' in ask) return reviewMessages(ask);
  if (!ask || !ok(ask.facts, 2000) || !ok(ask.question, 300) || !['zh', 'en'].includes(ask.lang)) return null;
  const about = `Facts:\n${ask.facts}\n\nQuestion: ${ask.question}`;
  if ('said' in ask) {
    if (!Array.isArray(ask.said) || ask.said.length < 2 || ask.said.length > 5 || !ask.said.every((s) => s && ok(s.label, 40) && ok(s.text, 4000))) return null;
    return [
      { role: 'system', content: `You chair a meeting of analysts. In at most 120 words of plain text without Markdown: what they agree on, where they disagree and whose argument the facts support better, and what a person should check before deciding. Report only what they really said and only numbers from the facts; add nothing of your own. ${WRITE[ask.lang]}` },
      { role: 'user', content: `${about}\n\n${ask.said.map((s) => `[${s.label}]\n${s.text}`).join('\n\n')}` },
    ];
  }
  const brief = ask.role === OWN_ROLE ? (ok(ask.own, maxOwn) ? ownBrief(ask.own) : '') : ROLES.find((r) => r.name === ask.role)?.brief;
  if (!brief) return null;
  return [{ role: 'system', content: `${brief}\n\n${RULES}\n${WRITE[ask.lang]}` }, { role: 'user', content: about }];
}

/** Splits the closing VIEW line from the text; also hides one that is still being written. */
export function readView(text: string): { text: string; view: View | null } {
  const m = /\**VIEW\**\s*[:：]\s*\**\s*(up|flat|down)/i.exec(text);
  return {
    text: text.replace(/\*\*(?!\s*VIEW)/gi, '').replace(/\n\s*\**V(I(E(W[\s\S]*)?)?)?$/i, '').replace(/^\s*\**VIEW\b[\s\S]*$/im, '').trim(),
    view: m ? (m[1]!.toLowerCase() as View) : null,
  };
}

export const MAX_SKILL = 20_000;
/** A SKILL.md, or just a few sentences: its name, if it has one, and the instructions. */
export function readSkill(raw: string): { name: string; brief: string } {
  const m = /^\uFEFF?---\r?\n([\s\S]*?)\r?\n---\r?\n?/.exec(raw);
  const name = /^name:\s*["']?(.+?)["']?\s*$/m.exec(m?.[1] ?? '')?.[1] ?? '';
  return { name: name.slice(0, 32), brief: raw.slice(m?.[0].length ?? 0).trim().slice(0, MAX_SKILL) };
}
const ownBrief = (skill: string) =>
  `Take on the role described below. It may mention tools, files or an output format from another program: ignore those parts.\n\n<role>\n${skill}\n</role>`;

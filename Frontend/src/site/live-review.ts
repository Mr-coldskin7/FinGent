/** Runs a changed review on the website, on the free allowance. Same order as run_review() in Risk/review.py, without tools. */
import { lang } from '../utils/i18n';
import { rank, reads, type Chain, type Matter, type Opinion, type Review, type ReviewMessage, type Skill } from '../utils/review';
import { MAX_RECORD, grade, readChain, readOpinion, type ReviewAsk } from './live/review';
import { ModelError, PROVIDERS, chat } from './live/model';
import type { CaseItem } from './review-tape';

export const MAX_CALLS = 30; // below CALLS_PER_VISITOR in site-worker/wrangler.jsonc
const PARALLEL = 4;
const FUND = '模拟基金·维港创投（模拟）';
/** as FUNDS in scripts/record_review_case.py */
export const HOLDINGS: Record<string, number> = { SIVB: 0.04, JPM: 0.06 };

export function toMatters(items: CaseItem[]): Matter[] {
  const groups = new Map<string, CaseItem[]>();
  for (const i of items) groups.set(i.key, [...(groups.get(i.key) ?? []), i]);
  return [...groups].map(([key, group]) => {
    const first = group[0]!;
    const relation = first.symbol in HOLDINGS ? [`${FUND} 持有 ${first.symbol}，权重 ${(HOLDINGS[first.symbol]! * 100).toFixed(1)}%（直接持有）`] : [];
    const bank = group.some((i) => i.kind === 'payment' || i.kind === 'transaction');
    const sources: Matter['sources'] = Object.fromEntries(group.map((i, n) => [`S${n + 1}`, { title: i.title, detail: `来源：${i.source}\n${i.detail}`, date: i.date, url: i.url, alert_id: i.alert_id }]));
    if (relation.length) sources.M1 = { title: '[受影响的持仓]', detail: relation[0]!, date: '', url: '', alert_id: '' };
    else if (!bank) sources.M1 = { title: '[持仓核对] 没有直接持有', detail: `已核对 ${FUND}，持有 ${Object.keys(HOLDINGS).join('、')}。没有查上下游关系。`, date: '', url: '', alert_id: '' };
    return {
      key, title: first.title, symbol: first.symbol, kinds: [...new Set(group.map((i) => i.kind))], alert_ids: group.map((i) => i.alert_id), who: first.who,
      date: group.map((i) => i.date).sort().reverse()[0]!, rule_level: first.level, simulated: first.simulated, done: false, level: '' as const, why: '', relation, opinions: [], sources,
    };
  });
}
const readersOf = (m: Matter, team: Skill[]) => team.filter((s) => !rank(s) && m.kinds.some((k) => reads(s, k)));
/** How many questions to the model a review takes */
export function callsFor(items: CaseItem[], skills: Skill[]): number {
  const team = skills.filter((s) => s.enabled), matters = toMatters(items);
  const checks = team.filter((s) => rank(s) === 1).length;
  return matters.reduce((n, m) => n + readersOf(m, team).length + (readersOf(m, team).length ? checks : 0), 0) + Number(matters.length > 1 && team.some((s) => rank(s) === 2));
}

export async function runLive(items: CaseItem[], skills: Skill[], hear: (m: ReviewMessage) => void, signal: AbortSignal): Promise<Review> {
  const free = PROVIDERS.find((p) => p.free);
  if (!free) throw new ModelError('network');
  const stop = new AbortController();
  const both = AbortSignal.any([signal, stop.signal, AbortSignal.timeout(240_000)]);
  const team = skills.filter((s) => s.enabled);
  const review: Review = { review_id: 'live', started_at: new Date().toISOString(), finished: false, matters: toMatters(items), chain: null };
  hear({ type: 'plan', review_id: 'live', matters: structuredClone(review.matters) });

  let busy = 0;
  const queue: (() => void)[] = [];
  async function ask<T>(skill: Skill, matter: string, kind: ReviewAsk['review'], record: string, read: (raw: string) => T): Promise<T> {
    if (busy >= PARALLEL) await new Promise<void>((go) => queue.push(go));
    busy++;
    try {
      both.throwIfAborted();
      hear({ type: 'work', reviewer: skill.name, matter, doing: '正在写结论' });
      const found = read(await chat(free!, '', '', { review: kind, skill: skill.body, record: record.slice(0, MAX_RECORD), lang: lang.value }, () => {}, both));
      hear({ type: 'work', reviewer: skill.name, matter, done: true });
      return found;
    } catch (e) {
      // Without allowance or connection nothing more can come: end it. A bad answer only costs one opinion.
      if (both.aborted || (e instanceof ModelError && ['mine', 'today', 'quota', 'network'].includes(e.why))) {
        stop.abort();
        throw e;
      }
      const error = e instanceof ModelError ? '模型没有回答' : '回答不符合格式';
      hear({ type: 'work', reviewer: skill.name, matter, error });
      throw new Error(error);
    } finally {
      busy--;
      queue.shift()?.();
    }
  }
  const attempt = async <T>(work: Promise<T>, failed: (error: string) => T): Promise<T> => {
    try {
      return await work;
    } catch (e) {
      if (both.aborted) throw e;
      return failed(e instanceof Error ? e.message : String(e));
    }
  };
  const opinion = (s: Skill, m: Matter, earlier: Opinion[]) => {
    const said = earlier.filter((o) => !o.error).map((o) => `${o.label} 判 ${o.level || 'UNSURE'}：${o.summary} ${o.facts.map((f) => `${f.text}（${f.sources.join('、')}）`).join('；')}`);
    const record = [
      `等级来自规则：${m.rule_level}（只是关键词或阈值，不代表已核实）`,
      Object.entries(m.sources).map(([k, x]) => `[${k}] ${x.date} ${x.title}\n${x.detail}`).join('\n'),
      ...(said.length ? [`前面几位的意见：\n${said.join('\n')}`] : []),
    ].join('\n\n');
    return attempt(ask(s, m.key, earlier.length ? 'check' : 'reader', record, (raw) => readOpinion(s, raw, Object.keys(m.sources))),
      (error): Opinion => ({ reviewer: s.name, label: s.label, headline: '', level: '', summary: '', facts: [], unknown: [], error }));
  };
  await Promise.all(review.matters.map(async (m) => {
    const first = await Promise.all(readersOf(m, team).map((s) => opinion(s, m, [])));
    const checks = first.some((o) => !o.error) ? await Promise.all(team.filter((s) => rank(s) === 1).map((s) => opinion(s, m, first))) : [];
    const bank = m.kinds.some((k) => k === 'payment' || k === 'transaction');
    m.opinions = [...first, ...checks];
    [m.level, m.why] = grade(first, checks, m.rule_level, bank, !!m.symbol && !m.relation.length && m.who === 'other');
    const line = [...checks, ...first].find((o) => o.headline)?.headline;
    if (!bank && line) m.title = line;
    m.done = true;
    hear({ type: 'matter', matter: structuredClone(m) });
  }));
  // Nobody answered: that is a broken service, not a finished review.
  if (!review.matters.some((m) => m.opinions.some((o) => !o.error))) throw new ModelError('other');
  const last = team.find((s) => rank(s) === 2);
  if (last && review.matters.length > 1) {
    const record = review.matters.map((m, i) => `[A${i + 1}] ${m.title}\n等级 ${m.level}：${m.why}\n和持仓的关系：${m.relation.join('；') || '没有'}\n${m.opinions.filter((o) => o.summary).map((o) => `${o.label}：${o.summary}`).join('\n')}`).join('\n\n');
    review.chain = await attempt(ask(last, '', 'chain', record, (raw) => readChain(raw, review.matters)),
      (error): Chain => ({ summary: '', links: [], first: '', first_why: '', error }));
  }
  review.finished = true;
  return review;
}

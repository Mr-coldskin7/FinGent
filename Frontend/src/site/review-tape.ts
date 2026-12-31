/** 官网的审查台。原样的案例播放录好的真实审查（scripts/record_review_case.py）；改过任何东西就用免费额度现场跑。都只留在页面里。 */
import { ref } from 'vue';
import { friendlyError } from '../utils/errors';
import { tx } from '../utils/i18n';
import { sources as feeds, type Source } from '../utils/inbox';
import { CATEGORY, skills, type Item, type Matter, type Review, type ReviewMessage, type ReviewSource, type Skill } from '../utils/review';
import { MAX_CALLS, callsFor, runLive } from './live-review';
import { MAX_REVIEW_SKILL } from './live/review';
import { ModelError, PROVIDERS } from './live/model';
import tape from './review-demo.json';

export interface CaseItem extends Item { detail: string; url: string; source: string }
export const SPEED = 4;
export const caseItems = tape.items as CaseItem[];
/** 案例加上访客自己加的消息 */
export const items = ref<CaseItem[]>([...caseItems]);
export const caseTime = tape.now;
export const recordedAt = tape.recorded_at;
const steps = tape.steps as unknown as (ReviewMessage & { t: number })[];
/** 录制时实际用了多少秒 */
export const took = Math.round(steps[steps.length - 1]!.t);
export const ending = steps[steps.length - 1] as Extract<ReviewMessage, { type: 'done' }>;
/** 审查台点了信息源之后要显示的消息：固定来源给的是类别，自己加的都是 rss */
export const ofCategory = (category: string): CaseItem[] => items.value.filter((i) => (CATEGORY[i.kind] ?? 'rss') === category);
/** 页面上的结果是哪一种 */
export const shownKind = ref<'' | 'tape' | 'live'>('');

const original = () => structuredClone(tape.skills) as Skill[];
const mine = ref<Source[]>([]);
let team = original();
let played: Review | null = null;
let count = 0;

/** 加一个信息源；消息没有经过检测规则，所以等级从低开始 */
export function addSource(name: string, found: { title: string; url?: string; date: string; symbol?: string }[]): void {
  const id = `own${++count}`;
  mine.value = [...mine.value, { id, name } as Source];
  items.value = [...items.value, ...found.map((f, n): CaseItem => {
    const symbol = (f.symbol ?? '').trim().toUpperCase();
    const alert_id = `${id}_${n}`;
    return { alert_id, key: symbol || alert_id, symbol, title: f.title.slice(0, 120), kind: `feed:${id}`, level: 'LOW', who: 'other', date: f.date, simulated: false, detail: f.title, url: f.url ?? '', source: name };
  })];
}
export function reset(): void {
  mine.value = [];
  items.value = [...caseItems];
  team = original();
  played = null;
  shownKind.value = '';
}
const same = (ids: string[]) => ids.length === caseItems.length && caseItems.every((i) => ids.includes(i.alert_id)) && JSON.stringify(team) === JSON.stringify(tape.skills);
const chosen = (ids: string[]) => items.value.filter((i) => ids.includes(i.alert_id));

const WHY: Partial<Record<ModelError['why'], () => string>> = {
  mine: () => tx('你今天的免费次数用完了，明天早上 8 点（北京时间）恢复。恢复原来的案例可以看录好的审查。'),
  today: () => tx('今天的免费额度已经被大家用完，明天早上 8 点（北京时间）恢复。恢复原来的案例可以看录好的审查。'),
};
const wait = (ms: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  const stop = () => {
    clearTimeout(timer);
    reject(new Error('stopped'));
  };
  const timer = setTimeout(() => {
    signal.removeEventListener('abort', stop);
    resolve();
  }, ms);
  signal.addEventListener('abort', stop, { once: true });
});
const show = () => {
  skills.value = structuredClone(team);
  feeds.value = [...mine.value];
};

export const recordedReview: ReviewSource = {
  demo: true,
  maxBody: MAX_REVIEW_SKILL,
  items: async () => items.value,
  latest: async () => structuredClone(played),
  prepare: async () => show(),
  plan(ids) {
    if (same(ids)) return { note: tx('没有改动，会播放录好的审查。') };
    if (!PROVIDERS.some((p) => p.free)) return { problem: tx('现场审查暂时用不了，请恢复原来的案例。') };
    const calls = callsFor(chosen(ids), team);
    if (calls > MAX_CALLS) return { problem: tx('这个范围要问模型 {0} 次，免费额度一次最多 {1} 次，请少选一些。', calls, MAX_CALLS) };
    return { note: tx('你改过范围或角色，会用免费额度现场审查，约问模型 {0} 次。', calls) };
  },
  async save(s) {
    const found = { ...s, body: s.body.slice(0, MAX_REVIEW_SKILL), tools: [] };
    if (!s.name) team = [{ ...found, name: `own${++count}` }, ...team];
    else {
      const before = (tape.skills as Skill[]).find((x) => x.name === s.name);
      const plain = before && JSON.stringify({ ...before, tools: [], changed: false }) === JSON.stringify({ ...found, changed: false });
      team = team.map((x) => (x.name !== s.name ? x : plain ? structuredClone(before) : { ...found, changed: !!before }));
    }
    show();
  },
  async forget(name) {
    const before = original().find((s) => s.name === name);
    team = before ? team.map((s) => (s.name === name ? before : s)) : team.filter((s) => s.name !== name);
    show();
  },
  async run(ids, hear, signal) {
    played = null;
    shownKind.value = '';
    if (!same(ids)) {
      try {
        played = await runLive(chosen(ids), team, hear, signal);
      } catch (e) {
        if (signal.aborted) throw e;
        const known = e instanceof ModelError ? WHY[e.why]?.() : '';
        throw new Error(known || (e instanceof ModelError ? tx('现场审查没有完成，请稍后再试。') : friendlyError(e)));
      }
      shownKind.value = 'live';
      hear({ type: 'done', review: structuredClone(played) });
      return;
    }
    let at = 0;
    for (const step of steps) {
      await wait(((step.t - at) * 1000) / SPEED, signal);
      at = step.t;
      const { t: _t, ...message } = structuredClone(step);
      if (message.type === 'done') {
        played = structuredClone(message.review);
        shownKind.value = 'tape';
      }
      hear(message as ReviewMessage);
    }
  },
  async decide(id, d) {
    const matter = played?.matters.find((m: Matter) => m.alert_ids.includes(id));
    if (!matter) return;
    matter.open = [];
    matter.decided = { status: d.action === 'confirm' ? 'confirmed' : 'ignored', decision: d.decision ?? (matter.simulated && d.action === 'ignore' ? 'dismissed' : null), note: d.note };
  },
};

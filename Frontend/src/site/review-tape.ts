/** 官网的审查台：播放一次录好的真实审查（scripts/record_review_case.py）。结论只留在页面里。 */
import { CATEGORY, skills, type Item, type Matter, type Review, type ReviewMessage, type ReviewSource, type Skill } from '../utils/review';
import tape from './review-demo.json';

export interface CaseItem extends Item { detail: string; url: string; source: string }
export const SPEED = 4;
export const items = tape.items as CaseItem[];
export const caseTime = tape.now;
export const recordedAt = tape.recorded_at;
const steps = tape.steps as unknown as (ReviewMessage & { t: number })[];
/** 录制时实际用了多少秒 */
export const took = Math.round(steps[steps.length - 1]!.t);
export const ending = steps[steps.length - 1] as Extract<ReviewMessage, { type: 'done' }>;
/** 审查台点了信息源或原始预警之后要显示的消息 */
export const ofCategory = (category: string): CaseItem[] => items.filter((i) => CATEGORY[i.kind] === category);

let played: Review | null = null;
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

export const recordedReview: ReviewSource = {
  fixed: true,
  items: async () => items,
  latest: async () => structuredClone(played),
  prepare: async () => { skills.value = tape.skills as Skill[]; },
  async run(_ids, hear, signal) {
    played = null;
    let at = 0;
    for (const step of steps) {
      await wait(((step.t - at) * 1000) / SPEED, signal);
      at = step.t;
      const { t: _t, ...message } = structuredClone(step);
      if (message.type === 'done') played = structuredClone(message.review);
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

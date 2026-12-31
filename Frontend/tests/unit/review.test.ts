import { expect, it } from 'vitest';
import { emptySkill, matterCount, pick, reads, wire, within, type Item } from '../../src/utils/review';

const skill = (covers: string[]) => ({ ...emptySkill(), covers });
const item = (more: Partial<Item>): Item => ({ alert_id: 'a', key: 'NVDA', symbol: 'NVDA', title: 't', kind: 'news', level: 'LOW', who: 'held', date: '2026-12-31', simulated: false, ...more });

it('接入的信息源默认交给查新闻的角色，断开后可以再连上', () => {
  const news = skill(['news']);
  expect(reads(news, 'feed:a')).toBe(true);
  const cut = skill(wire(news, 'feed:a', false));
  expect(cut.covers).toEqual(['news', '-feed:a']);
  expect(reads(cut, 'feed:a')).toBe(false);
  expect(reads(cut, 'feed:b')).toBe(true);
  expect(wire(cut, 'feed:a', true)).toEqual(['news']);
  expect(wire(skill(['market']), 'feed:a', true)).toEqual(['market', 'feed:a']);
  expect(wire(skill(['market', 'news']), 'news', false)).toEqual(['market']);
});

it('按信息源、对象和时间圈定范围，同一家公司算一件事', () => {
  const today = new Date(2026, 11, 31);
  expect(within('2026-12-29', 3, today)).toBe(true);
  expect(within('2026-12-28', 3, today)).toBe(false);
  const items = [item({}), item({ alert_id: 'b' }), item({ key: 'x', kind: 'payment', who: 'party' }), item({ key: 'y', date: '2026-04-15' })];
  expect(matterCount(pick(items, { off: [], who: '', days: 7 }, today))).toBe(2);
  expect(pick(items, { off: ['news'], who: '', days: 0 }, today).map((i) => i.key)).toEqual(['x']);
  expect(pick(items, { off: [], who: 'held', days: 0 }, today)).toHaveLength(3);
});

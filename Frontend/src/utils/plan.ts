/** 会诊编排：同一步并行，后一步能看到前面角色的结论（后端字段 plan）。 */
export type Plan = string[][];

export const MAX_STEPS = 4;

/** 让编排与当前选中的角色一致：去掉未选中的，新选中的放进最后一步。 */
export function syncPlan(plan: Plan, selected: string[]): Plan {
  const kept = plan.map((s) => s.filter((n) => selected.includes(n))).filter((s) => s.length);
  const known = new Set(kept.flat());
  const added = selected.filter((n) => !known.has(n));
  if (!added.length) return kept;
  if (!kept.length) return [added];
  return [...kept.slice(0, -1), [...kept[kept.length - 1]!, ...added]];
}

/** 把角色提前（-1）或推后（+1）一步；推过最后一步时新开一步。 */
export function moveAgent(plan: Plan, name: string, dir: -1 | 1): Plan {
  const from = plan.findIndex((s) => s.includes(name));
  if (from < 0 || !canMove(plan, name, dir)) return plan;
  const steps = plan.map((s) => s.filter((n) => n !== name));
  const to = from + dir;
  if (to < 0) steps.unshift([name]);
  else if (to >= steps.length) steps.push([name]);
  else steps[to]!.push(name);
  return steps.filter((s) => s.length);
}

export function canMove(plan: Plan, name: string, dir: -1 | 1): boolean {
  const from = plan.findIndex((s) => s.includes(name));
  if (from < 0) return false;
  const to = from + dir;
  if (to >= 0 && to < plan.length) return true;
  // 需要新开一步：独占一步时移动没有意义，步数也有上限
  return plan[from]!.length > 1 && plan.length < MAX_STEPS;
}

/** 只有一步等于全部并行，不需要发给后端。 */
export function planPayload(plan: Plan): Plan | undefined {
  return plan.length > 1 ? plan : undefined;
}

const KEY = 'fingent.agentPlans';

export function loadPlans(): Record<string, Plan> {
  try {
    const raw: unknown = JSON.parse(localStorage.getItem(KEY) || '{}');
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
    const ok = (p: unknown): p is Plan =>
      Array.isArray(p) && p.every((s) => Array.isArray(s) && s.every((n) => typeof n === 'string'));
    return Object.fromEntries(Object.entries(raw).filter(([, p]) => ok(p))) as Record<string, Plan>;
  } catch {
    return {};
  }
}

export function savePlans(plans: Record<string, Plan>): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(plans));
  } catch {
    // 隐私模式下无法保存，本次编排仍然有效
  }
}

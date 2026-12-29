/** 工作流 = 角色组成的有向无环图；连线 [a, b] 表示 b 等 a 完成，并能看到 a 的结论。 */
import { tx } from './i18n';
export type Edge = [string, string];
export interface FlowNode {
  agent: string;
  x: number;
  y: number;
}
export interface Workflow {
  id: string;
  name: string;
  nodes: FlowNode[];
  edges: Edge[];
}

export const MAX_NODES = 10;
export const MAX_DEPTH = 5;
const COL = 270;
const ROW = 120;

/** 每个角色所在的层（从 0 开始）；有循环时返回 null。 */
export function levels(names: string[], edges: Edge[]): Record<string, number> | null {
  const level: Record<string, number> = Object.fromEntries(names.map((n) => [n, 0]));
  for (let round = 0; round <= names.length; round++) {
    let changed = false;
    for (const [a, b] of edges) {
      if (level[b]! <= level[a]!) {
        level[b] = level[a]! + 1;
        changed = true;
      }
    }
    if (!changed) return level;
  }
  return null;
}

/** 不能连线的原因；可以连则返回空串。 */
export function connectError(names: string[], edges: Edge[], a: string, b: string): string {
  if (a === b) return tx('不能连到自己');
  if (edges.some(([x, y]) => x === a && y === b)) return tx('已经连过了');
  const next = levels(names, [...edges, [a, b]]);
  if (!next) return tx('这样会形成循环，两个角色会互相等待');
  if (Math.max(...Object.values(next)) >= MAX_DEPTH) return tx('一条链最多 {0} 个角色', MAX_DEPTH);
  return '';
}

/** 按依赖从左到右排好，每列垂直居中。 */
export function arrange(nodes: FlowNode[], edges: Edge[]): FlowNode[] {
  const level = levels(nodes.map((n) => n.agent), edges);
  if (!level) return nodes;
  const columns: string[][] = [];
  for (const n of nodes) (columns[level[n.agent]!] ??= []).push(n.agent);
  const tallest = Math.max(...columns.map((c) => c.length));
  return nodes.map((n) => {
    const column = columns[level[n.agent]!]!;
    const row = column.indexOf(n.agent) + (tallest - column.length) / 2;
    return { agent: n.agent, x: level[n.agent]! * COL, y: row * ROW };
  });
}

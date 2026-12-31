/** 工作流 = 角色组成的有向无环图；连线 [a, b] 表示 b 等 a 完成，并能看到 a 的结论。
 * 数据源也是画布上的节点（id 以 source: 开头），只能作为起点：连到谁，谁才看得到它的记录。 */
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
  /** risk = 给风险指挥中心用；旧数据没有这一项 */
  mode?: Mode;
}
export type Mode = 'chat' | 'risk';

export const MAX_NODES = 10;
export const MAX_DEPTH = 5;
/** 发给后端的图；没有 inputs = 每个角色都能看到全部数据源 */
export interface Graph { nodes: string[]; edges: Edge[]; inputs?: [string, string][] | null }

const PREFIX = 'source:';
export const SOURCES: Record<string, { label: string; about: string }> = {
  alert: { label: '相关预警', about: '同一家公司、上下游或同一交易方的其他预警' },
  relation: { label: '上下游关系', about: '供应商和客户的关系图谱' },
  financials: { label: '财报', about: '美国上市公司的 SEC 财报和异常指标' },
  transaction: { label: '银行流水', about: '同一交易方的转账记录，可以导入表格' },
  payment: { label: '付款记录', about: '同一收付款方的付款指令，可以导入表格' },
  feed: { label: '信息源', about: '你添加的 RSS 里提到它的内容' },
  note: { label: '监测公司', about: '你导入的公司名单和备注' },
};
export const isSource = (id: string): boolean => id.startsWith(PREFIX);
export const sourceId = (kind: string): string => PREFIX + kind;
export const kindOf = (id: string): string => id.slice(PREFIX.length);

export function toGraph(names: string[], edges: Edge[]): Graph {
  const graph: Graph = { nodes: names.filter((n) => !isSource(n)), edges: edges.filter(([a]) => !isSource(a)) };
  if (names.some(isSource)) graph.inputs = edges.filter(([a]) => isSource(a)).map(([a, b]) => [kindOf(a), b]);
  return graph;
}
/** 所有数据源连到所有角色，作为编排的起点 */
export function fullCanvas(roles: string[], edges: Edge[]): { nodes: FlowNode[]; edges: Edge[] } {
  const kinds = Object.keys(SOURCES).map(sourceId);
  const all: Edge[] = [...kinds.flatMap((k) => roles.map((r): Edge => [k, r])), ...edges];
  return { nodes: arrange([...kinds, ...roles].map((agent) => ({ agent, x: 0, y: 0 })), all), edges: all };
}

/** 链路首尾固定的环节。right 是最右边一列的下一列。 */
export function stepPlaces(placed: FlowNode[]): { step: string; x: number; y: number }[] {
  if (!placed.length) return [];
  const xs = placed.map((n) => n.x), ys = placed.map((n) => n.y);
  const left = Math.min(...xs) - COL, right = Math.max(...xs) + COL, middle = (Math.min(...ys) + Math.max(...ys)) / 2;
  return [
    { step: '发现', x: left, y: middle - 90 }, { step: '关联对象', x: left, y: middle + 40 }, { step: '分级', x: right, y: middle - 20 },
    { step: '人工确认', x: right + COL - 20, y: middle - 90 }, { step: '推送', x: right + COL - 20, y: middle + 40 },
  ];
}
/** 固定环节和图之间的连线：关联到数据源，最后的角色到分级，再到确认和推送 */
export function stepEdges(ids: string[], edges: Edge[]): Edge[] {
  const last = ids.filter((r) => !isSource(r) && !edges.some(([a]) => a === r));
  return [
    ...ids.filter(isSource).map((s): Edge => ['关联对象', s]), ...last.map((r): Edge => [r, '分级']),
    ['分级', '人工确认'], ['分级', '推送'],
  ];
}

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
  if (isSource(b)) return tx('数据源只能作为起点');
  if (edges.some(([x, y]) => x === a && y === b)) return tx('已经连过了');
  if (isSource(a)) return '';
  names = names.filter((n) => !isSource(n));
  edges = edges.filter(([x]) => !isSource(x));
  const next = levels(names, [...edges, [a, b]]);
  if (!next) return tx('这样会形成循环，两个角色会互相等待');
  if (Math.max(...Object.values(next)) >= MAX_DEPTH) return tx('一条链最多 {0} 个角色', MAX_DEPTH);
  return '';
}

/** 按依赖从左到右排好，每列垂直居中。 */
export function arrange(nodes: FlowNode[], edges: Edge[]): FlowNode[] {
  const level = levels(nodes.map((n) => n.agent), edges);
  if (!level) return nodes;
  // 有数据源时，第一列只放数据源
  if (nodes.some((n) => isSource(n.agent)) && nodes.some((n) => !isSource(n.agent) && !level[n.agent]))
    for (const n of nodes) if (!isSource(n.agent)) level[n.agent] = levels(nodes.filter((x) => !isSource(x.agent)).map((x) => x.agent), edges.filter(([a]) => !isSource(a)))![n.agent]! + 1;
  const columns: string[][] = [];
  const height = (id: string) => (isSource(id) ? 74 : ROW);
  for (const n of nodes) (columns[level[n.agent]!] ??= []).push(n.agent);
  const tall = (c: string[]) => c.length * height(c[0]!);
  const tallest = Math.max(...columns.map(tall));
  return nodes.map((n) => {
    const column = columns[level[n.agent]!]!;
    const y = column.indexOf(n.agent) * height(n.agent) + (tallest - tall(column)) / 2;
    return { agent: n.agent, x: level[n.agent]! * COL, y };
  });
}

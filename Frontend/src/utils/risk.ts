/** 风险指挥中心的现场会诊：类型、流式读取，以及把后端步骤归并成页面状态。 */
import { ref } from 'vue';
import { tr, tx } from './i18n';
import { API_BASE, apiFetch } from './api';
import { httpError } from './errors';
import { call } from './studio';
import type { Graph } from './workflow';

export type Level = 'HIGH' | 'MEDIUM' | 'LOW';
export interface Step {
  timestamp: string;
  agent: string;
  agent_label: string;
  step_type: string;
  title: string;
  detail: string;
}
export type AmlRecommendation = '建议上报' | '补充资料' | '建议排除';
export interface AmlReason { text: string; tx_ids: string[] }
export interface AmlResult {
  recommendation: AmlRecommendation;
  summary: string;
  reasons: AmlReason[];
  missing: string[];
  /** recommendation 为空 = 这个角色没有完成，原因在 error */
  opinions: { agent: string; agent_label: string; recommendation: AmlRecommendation | null; summary: string; reasons: AmlReason[]; rejected_tx_ids: string[]; error: string }[];
}
export interface Alert {
  alert_id: string;
  symbol: string | null;
  title: string;
  risk_level: Level;
  created_at: string;
  impact_analysis: string;
  affected_holdings: { portfolio_id: string; portfolio_name: string; symbol: string; relation: string; weight: number; transmission_path: string[]; impact_note: string }[];
  action_recommendations: string[];
  human_confirm_items: { id: string; text: string; checked: boolean }[];
  evidence: { id: string; title: string; source_type: string; url: string; excerpt: string }[];
  agent_votes: { agent: string; agent_label: string; vote: string; summary: string; degraded?: boolean }[];
  consultation_steps: Step[];
  status: 'pending' | 'confirmed' | 'ignored';
  resolution: { resolved_at: string; note?: string; reason?: string; decision?: string | null } | null;
  /** 列表和详情接口附带：来源类别、是否模拟、是否真的会诊过 */
  category?: string;
  category_label?: string;
  is_simulated?: boolean;
  /** 只有自己能看到；否则所有账号共用 */
  private?: boolean;
  consulted?: boolean;
  /** 会诊过才有：当时用到的材料和工作流 */
  materials?: Material[];
  workflow?: Graph | null;
  /** 只有可疑交易案例会诊后才有 */
  aml_panel?: AmlResult | null;
  /** 只有风控大脑会诊过的预警才有下面几项 */
  risk_score?: number;
  risk_drivers?: string[];
  stress_tests?: { portfolio_name: string; scenario: string; portfolio_impact_pct: number; impacts: unknown[]; not_counted: string[] }[];
}
export interface Holding {
  symbol: string;
  name: string;
  as_of: string;
  return_1d: number;
  sigma: number | null;
  /** 命中的异动规则；空 = 当日正常 */
  triggers: string[];
  event: Record<string, unknown>;
}

/** 一个环节的实际状态，由后端按存下来的记录给出 */
export interface FlowStep { step: string; state: 'done' | 'waiting' | 'none' | 'failed' | 'dry_run'; text: string; at: string | null }
export interface AlertList {
  alerts: Alert[];
  categories: { id: string; label: string; count: number }[];
  counts: { pending: number; simulated: number };
}
export interface AlertDetail { alert: Alert; event: { source_name?: string } | null; flow: FlowStep[]; /** where a consultation on the website came from */ note?: string }
/** 会诊会用到的一条材料；kind 就是它的数据源 */
export interface Material { kind: string; label: string; title: string; detail: string; date: string; alert_id: string; simulated: boolean; for_roles: boolean }
/** 会诊前就能知道的：材料，以及没选工作流时由谁会诊 */
export interface Team { materials: Material[]; roles: string[]; edges: [string, string][] }
export interface Decision { action: 'confirm' | 'ignore'; decision?: 'confirmed_suspicious' | 'escalated'; checked: string[]; note: string }

/** 会诊的对象：一个新事件，或一条已有的预警（结论写回这条预警） */
export type Subject = { event: Record<string, unknown> | string } | { alert_id: string; aml: boolean };
/** 别的页面请求的会诊；风险指挥中心取走后清空 */
export const requested = ref<(Subject & { title: string }) | null>(null);
/** 别的页面要求打开的预警；风险指挥中心取走后清空 */
export const opened = ref<string | null>(null);
/** 可疑交易和付款指令：不涉及买卖，结论有三种 */
export const isCase = (a: Alert): boolean => a.category === 'aml' || a.category === 'payment';

/** 风险指挥中心从这里取数。官网可以换成一份导出的 JSON；没有 decide 或不是 live 时不显示对应按钮。 */
export interface AlertSource {
  list(filter: { category: string; risk_level: string; status: string }): Promise<AlertList>;
  detail(id: string): Promise<AlertDetail>;
  decide?(id: string, d: Decision): Promise<unknown>;
  team(id: string): Promise<Team>;
  /** Runs a consultation without the backend: the website's demo */
  consult?(id: string, tell: (m: Message) => void, signal: AbortSignal): Promise<void>;
  /** 连着后端，可以发起会诊 */
  live?: boolean;
}
export async function decideAlert(id: string, d: Decision): Promise<Alert> {
  const { alert } = await call<{ alert: Alert }>(`/alerts/${encodeURIComponent(id)}/${d.action}`, 'POST', d.action === 'confirm'
    ? { checked_item_ids: d.checked, note: d.note, ...(d.decision ? { decision: d.decision } : {}) }
    : { reason: d.note });
  return alert;
}
export const liveAlerts: AlertSource = {
  list: (filter) => call<AlertList>(`/alerts?${new URLSearchParams([['sort', 'urgent'], ['limit', '200'], ...Object.entries(filter).filter(([, v]) => v)])}`),
  detail: (id) => call<AlertDetail>(`/alerts/${encodeURIComponent(id)}`),
  decide: decideAlert,
  team: (id) => call<Team>(`/risk/materials?${new URLSearchParams({ alert_id: id })}`),
  live: true,
};

export type Message =
  | { type: 'stage'; t_ms: number; stage: string; agent?: string; error?: boolean; vote?: string }
  | { type: 'tool'; t_ms: number; agent?: string; title: string; input?: string }
  | { type: 'thinking'; t_ms: number; agent?: string }
  | { type: 'reasoning'; t_ms: number; agent?: string; text: string }
  | { type: 'thought'; t_ms: number; agent?: string; text: string }
  | { type: 'steps'; t_ms: number; steps: Step[] }
  | { type: 'result'; alert_id: string }
  | { type: 'restart' }
  | { type: 'error'; error: string };

export interface Seat {
  name: string;
  status: 'running' | 'done' | 'error';
  vote?: string;
  doing: string;
}
export type LogEntry = Step & { t_ms: number };
/** What a page shows while roles work; the chat and the risk desk share it. */
export interface Activity {
  seats: Seat[];
  log: LogEntry[];
  /** 每个角色的模型推理原文 */
  thoughts: Record<string, string>;
}
export interface LiveRun extends Activity {
  title: string;
  startedAt: number;
  stage: string;
  /** 可疑交易会诊：环节不同，没有买卖投票 */
  aml: boolean;
}

/** 规则预警的标题以英文等级开头，页面已经用圆点显示等级 */
export const plainTitle = (a: Alert): string => tr(a.title.replace(/^(HIGH|MEDIUM|LOW)：/, ''));
export const STATUS = { pending: '待确认', confirmed: '已确认', ignored: '已忽略' };
export const CASE_STATUS: Record<string, string> = {
  pending: '待人工复核', confirmed_suspicious: '已确认可疑', escalated: '已升级合规上报', dismissed: '已标记误报',
};
/** 可疑交易有三种结论，不能只显示已确认或已忽略 */
export const PAYMENT_STATUS: Record<string, string> = {
  confirmed_suspicious: '已拒绝付款', escalated: '已升级处理', dismissed: '核实无误，已放行',
};
export const statusText = (a: Alert): string =>
  (a.category === 'payment' ? PAYMENT_STATUS : CASE_STATUS)[a.resolution?.decision ?? ''] ?? STATUS[a.status];
export const LEVELS: Record<Level, string> = { HIGH: '高风险', MEDIUM: '中风险', LOW: '低风险' };
export const VOTES: Record<string, string> = {
  STRONG_BUY: '强烈买入', BUY: '买入', HOLD: '观望', REDUCE: '减仓', SELL: '卖出', STRONG_SELL: '强烈卖出',
};
export const TRIGGERS: Record<string, string> = {
  volatility_2sigma: '波动异常', volume_spike: '放量', ma20_breakdown: '跌破 MA20', ma50_breakdown: '跌破 MA50',
};
const STAGES: Record<string, string> = {
  preprocess: '识别事件', route: '识别事件', agent_start: '角色分析', agent_done: '角色分析',
  debate: '正反辩论', voting: '汇总投票', aml_summary: '汇总意见', stress_test: '压力测试',
};

/** 进度条上的环节，最后一步由人完成 */
export const STAGE_ORDER = ['识别事件', '角色分析', '正反辩论', '汇总投票', '压力测试', '人工确认'];
export const AML_STAGES = ['识别事件', '角色分析', '汇总意见', '人工确认'];

/** '{"symbol": "NVDA"}' -> 'NVDA' */
const inputText = (raw = ''): string =>
  [...raw.matchAll(/: ?['"]?([^'",{}[\]]+)/g)].map((m) => m[1]!.trim()).filter(Boolean).join(' ').slice(0, 60);

/** Tool calls, results and thoughts of single roles. */
export function applyActivity(run: Activity, m: Message): void {
  if (m.type === 'steps') {
    for (const s of m.steps) {
      run.log.push({ ...s, t_ms: m.t_ms });
      const seat = run.seats.find((x) => x.name === s.agent);
      if (seat?.status === 'running' && s.step_type === 'tool_call') seat.doing = tx('整理结论');
    }
    return;
  }
  if (m.type === 'reasoning') {
    const who = m.agent ?? '';
    run.thoughts[who] = (run.thoughts[who] ?? '') + m.text;
    return;
  }
  if (m.type !== 'tool' && m.type !== 'thinking' && m.type !== 'thought') return;
  if (m.type === 'thought') {
    run.log.push({
      t_ms: m.t_ms, timestamp: '', agent: m.agent ?? '', agent_label: '', step_type: 'thought', title: tx('思考'), detail: m.text,
    });
    return;
  }
  const seat = run.seats.find((s) => s.name === m.agent);
  if (!seat || seat.status !== 'running') return;
  seat.doing = m.type === 'thinking' ? tx('模型正在思考') : [tr(m.title), inputText(m.input)].filter(Boolean).join(tx('：'));
}

export function applyMessage(run: LiveRun, m: Message): void {
  if (m.type === 'restart') {
    Object.assign(run, { stage: STAGE_ORDER[0], seats: [], log: [], thoughts: {} });
    return;
  }
  if (m.type === 'stage') {
    run.stage = STAGES[m.stage] ?? run.stage;
    if (!m.agent) return;
    let seat = run.seats.find((s) => s.name === m.agent);
    if (m.stage === 'agent_start') {
      if (!seat) run.seats.push((seat = { name: m.agent, status: 'running', doing: tx('阅读材料') }));
    } else if (m.stage === 'agent_done' && seat) {
      seat.status = m.error ? 'error' : 'done';
      seat.vote = m.vote;
      seat.doing = '';
    }
  } else applyActivity(run, m);
}

/** 日志里的一行摘要：工具返回的原始 JSON 只在展开后显示，失败要直说。 */
export function brief(s: Step): { title: string; text: string; failed: boolean } {
  const title = tr(s.title.replace(/：([A-Z_]+)$/, (all, v: string) => (VOTES[v] ? `：${VOTES[v]}` : all)));
  if (s.step_type !== 'tool_call') return { title, text: tr(s.detail), failed: false };
  const failed = /"status": ?"error"|（失败）$|^\[(资料不足|检索不可用)/.test(s.detail + s.title);
  return { title, text: failed ? tx('没有取到数据') : /^[[{]/.test(s.detail) ? tx('已取得数据') : tr(s.detail), failed };
}

/** 逐条读取 SSE；连接中断而没有结果时由调用方判断。 */
export const streamConsultation = (body: unknown, onMessage: (m: Message) => void, signal: AbortSignal): Promise<void> =>
  streamEvents('/risk/stream', body, onMessage, signal);
export async function streamEvents<M>(path: string, body: unknown, onMessage: (m: M) => void, signal: AbortSignal): Promise<void> {
  const res = await apiFetch(`${API_BASE}/api/v1${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw httpError(res.status, (await res.json().catch(() => null))?.detail);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';
    for (const line of lines) if (line.startsWith('data:')) onMessage(JSON.parse(line.slice(5)) as M);
    if (done) return;
  }
}

export const clock = (ms: number): string => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;

/** 风险指挥中心的现场会诊：类型、流式读取，以及把后端步骤归并成页面状态。 */
import { ref } from 'vue';
import { tr, tx } from './i18n';
import { API_BASE, apiFetch } from './api';
import { httpError } from './errors';

export type Level = 'HIGH' | 'MEDIUM' | 'LOW';
export interface Step {
  timestamp: string;
  agent: string;
  agent_label: string;
  step_type: string;
  title: string;
  detail: string;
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
  resolution: { resolved_at: string; note?: string; reason?: string } | null;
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

/** 别的页面请求的会诊；现场会诊页取走后清空 */
export const requested = ref<{ event: Record<string, unknown>; title: string } | null>(null);

export type Message =
  | { type: 'stage'; t_ms: number; stage: string; agent?: string; error?: boolean; vote?: string }
  | { type: 'tool'; t_ms: number; agent?: string; title: string; input?: string }
  | { type: 'thinking'; t_ms: number; agent?: string }
  | { type: 'reasoning'; t_ms: number; agent?: string; text: string }
  | { type: 'thought'; t_ms: number; agent?: string; text: string }
  | { type: 'steps'; t_ms: number; steps: Step[] }
  | { type: 'result'; alert_id: string }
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
}

export const LEVELS: Record<Level, string> = { HIGH: '高风险', MEDIUM: '中风险', LOW: '低风险' };
export const VOTES: Record<string, string> = {
  STRONG_BUY: '强烈买入', BUY: '买入', HOLD: '观望', REDUCE: '减仓', SELL: '卖出', STRONG_SELL: '强烈卖出',
};
export const TRIGGERS: Record<string, string> = {
  volatility_2sigma: '波动异常', volume_spike: '放量', ma20_breakdown: '跌破 MA20', ma50_breakdown: '跌破 MA50',
};
const STAGES: Record<string, string> = {
  preprocess: '识别事件', route: '识别事件', agent_start: '角色分析', agent_done: '角色分析',
  debate: '正反辩论', voting: '汇总投票', stress_test: '压力测试',
};

/** 进度条上的环节，最后一步由人完成 */
export const STAGE_ORDER = ['识别事件', '角色分析', '正反辩论', '汇总投票', '压力测试', '人工确认'];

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
export async function streamConsultation(
  body: unknown, onMessage: (m: Message) => void, signal: AbortSignal,
): Promise<void> {
  const res = await apiFetch(`${API_BASE}/api/v1/risk/stream`, {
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
    for (const line of lines) if (line.startsWith('data:')) onMessage(JSON.parse(line.slice(5)) as Message);
    if (done) return;
  }
}

export const clock = (ms: number): string => `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;

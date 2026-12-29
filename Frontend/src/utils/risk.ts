/** 风险指挥中心的现场会诊：类型、流式读取，以及把后端步骤归并成页面状态。 */
import { API_BASE, apiFetch } from './api';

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

export type Message =
  | { type: 'stage'; t_ms: number; stage: string; agent?: string; error?: boolean; vote?: string }
  | { type: 'tool'; t_ms: number; agent?: string; title: string }
  | { type: 'steps'; t_ms: number; steps: Step[] }
  | { type: 'result'; alert_id: string }
  | { type: 'error'; error: string };

export interface Seat {
  name: string;
  status: 'running' | 'done' | 'error';
  vote?: string;
  doing: string;
}
export interface LiveRun {
  title: string;
  startedAt: number;
  stage: string;
  seats: Seat[];
  log: (Step & { t_ms: number })[];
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

export function applyMessage(run: LiveRun, m: Message): void {
  if (m.type === 'stage') {
    run.stage = STAGES[m.stage] ?? run.stage;
    if (!m.agent) return;
    let seat = run.seats.find((s) => s.name === m.agent);
    if (m.stage === 'agent_start') {
      if (!seat) run.seats.push((seat = { name: m.agent, status: 'running', doing: '阅读材料' }));
    } else if (m.stage === 'agent_done' && seat) {
      seat.status = m.error ? 'error' : 'done';
      seat.vote = m.vote;
      seat.doing = '';
    }
  } else if (m.type === 'tool') {
    const seat = run.seats.find((s) => s.name === m.agent);
    if (seat) seat.doing = m.title;
  } else if (m.type === 'steps') {
    for (const s of m.steps) {
      run.log.push({ ...s, t_ms: m.t_ms });
      const seat = run.seats.find((x) => x.name === s.agent);
      if (seat?.status === 'running' && s.step_type === 'tool_call') seat.doing = '整理结论';
    }
  }
}

/** 日志里的一行摘要：工具返回的原始 JSON 只在展开后显示，失败要直说。 */
export function brief(s: Step): { title: string; text: string; failed: boolean } {
  const title = s.title.replace(/：([A-Z_]+)$/, (all, v: string) => (VOTES[v] ? `：${VOTES[v]}` : all));
  if (s.step_type !== 'tool_call') return { title, text: s.detail, failed: false };
  const failed = /"status": ?"error"|（失败）$|^\[(资料不足|检索不可用)/.test(s.detail + s.title);
  return { title, text: failed ? '没有取到数据' : /^[[{]/.test(s.detail) ? '已取得数据' : s.detail, failed };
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
  if (!res.ok || !res.body) throw new Error(`会诊没有启动（HTTP ${res.status}）`);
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

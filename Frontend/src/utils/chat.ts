/** Turns chat responses into what the conversation view shows, and reads the SSE stream. */
import { tr, tx } from './i18n';
import type { AgentToolChain, ChatResponse, Decision, Message, ToolCall, VoteType } from '../types/index';
import { agentLabel } from './agents';
import { describeFilingsCall, describeToolResultTitle, type CitationReport } from './citations';
import { VOTES, applyActivity, type Activity } from './risk';

/** One line of the "how it got there" list under an answer. */
export interface TraceStep {
  title: string;
  text: string;
  detail?: string;
  agent?: string;
}

export interface ChatProgress extends Activity {
  stage: string;
  startedAt: number;
  /** Last real progress, and last sign of life (the backend pings every 15 s) */
  activeAt: number;
  heardAt: number;
}
export const newProgress = (): ChatProgress => {
  const now = Date.now();
  return { stage: 'start', seats: [], log: [], thoughts: {}, startedAt: now, activeAt: now, heardAt: now };
};

export const voteLabel = (vote: string | undefined): string => tx(VOTES[vote ?? ''] ?? vote ?? '');

const TOOL_NAMES: Record<string, string> = {
  get_stock_price: '获取股价',
  get_stock_basic_info: '获取基础信息',
  get_stock_company_info: '获取公司信息',
  get_stock_financial_statements: '获取财务报表',
  get_stock_financial_report_links: '获取财报链接',
  get_full_stock_analysis: '全面分析',
};
const ROUTES: Record<string, string> = {
  chat: '直接回复', sector: '板块/市场问答', screen: '自主选股', clarify: '先确认问题',
};

function toolSteps(steps: ToolCall[], agent?: string): TraceStep[] {
  return steps.flatMap((s): TraceStep[] => {
    if (s.type === 'tool_call') {
      const filings = describeFilingsCall(s.name ?? '', s.args);
      const args = Object.entries(s.args ?? {}).map(([k, v]) => `${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`).join(tx('，'));
      return [{ title: filings?.title ?? (tx(TOOL_NAMES[s.name ?? ''] ?? s.name ?? '') || tx('调用工具')), text: filings?.content ?? args, agent }];
    }
    if (s.type === 'tool_result') return [{ title: describeToolResultTitle(s.content ?? ''), text: '', detail: s.content, agent }];
    return [];
  });
}

export function buildTrace(data: ChatResponse): TraceStep[] {
  const out: TraceStep[] = [];
  const symbols = data.parse_result?.entities?.symbols?.join(tx('、'));
  if (symbols) out.push({ title: tx('识别股票'), text: symbols });
  const route = data.route_info;
  if (route) {
    const who = route.agents.map(agentLabel).join(tx('、'));
    out.push({ title: ROUTES[route.mode] ? tx(ROUTES[route.mode]!) : tx('交给 {0}', who), text: route.reason });
  }
  if (data.all_tool_chains?.length) for (const c of data.all_tool_chains) out.push(...toolSteps(c.steps ?? [], c.agent));
  else out.push(...toolSteps(data.tool_chain ?? [], data.agent_name));
  return out;
}

/** The model sometimes answers with JSON, bare or inside a markdown code block. */
export function extractJson(text: string): any | null {
  for (const candidate of [text, /```json\s*([\s\S]*?)\s*```/.exec(text)?.[1]]) {
    if (!candidate) continue;
    try {
      const value = JSON.parse(candidate);
      if (value && typeof value === 'object') return value;
    } catch {
      // not JSON: show it as text
    }
  }
  return null;
}

const failure = (text: string): Message => ({ role: 'assistant', content: text, failed: true, timestamp: new Date() });

export function toMessage(data: ChatResponse): Message {
  if (!data.success) return failure(tx('请求失败：{0}', tr(data.error) || tx('未知错误')));
  const base = { role: 'assistant' as const, timestamp: new Date(), raw: data, agentName: data.agent_name, stock: data.stock, trace: buildTrace(data) };

  if (data.status === 'waiting_for_clarification' || data.parse_result?.status === 'clarification_needed') {
    const c = data.parse_result?.clarification;
    const text = typeof c === 'string' ? c : c?.message;
    const options = typeof c === 'object' ? c.options : undefined;
    return { ...base, content: text || tx('请提供更多信息'), isClarification: true, options };
  }

  // Multi-agent: citations hang on each decision.
  if (data.all_tool_chains || data.final_decision || data.detailed_analysis) {
    const decisions = data.detailed_analysis?.decisions?.map((d: Decision, i: number) => ({
      ...d, agent: d.agent || (data.all_tool_chains?.[i] as AgentToolChain | undefined)?.agent,
    }));
    const analysis = data.detailed_analysis && { ...data.detailed_analysis, decisions };
    return { ...base, content: data.result || '', data: analysis, finalDecision: data.final_decision, multi: true };
  }

  const citations = data.citations ? (Object.values(data.citations)[0] as CitationReport | undefined) : undefined;
  const parsed = data.decision ? { decisions: [data.decision] } : extractJson(data.result ?? '');
  if (parsed?.decisions || parsed?.portfolio_suggestion) {
    const decisions = parsed.decisions?.map((d: Decision) => ({ ...d, citations: d.citations ?? citations }));
    return { ...base, content: '', data: { ...parsed, decisions }, citations };
  }
  return { ...base, content: data.result || tx('没有得到分析结果'), citations };
}

/** The final verdict of a multi-agent answer, whichever field the backend put it in. */
export function verdictOf(m: Message): { vote: VoteType; confidence: number; position: number; reason: string } | null {
  const d = m.data?.final_decision;
  if (d) return { vote: d.vote, confidence: d.confidence, position: d.target_position_pct, reason: d.reason };
  const f = m.finalDecision;
  if (f?.final_vote) return { vote: f.final_vote, confidence: f.confidence, position: f.target_position_pct, reason: f.suggestion };
  return null;
}

/** What the backend keeps for each question. */
export interface ChatItem { created_at: string; question: string; response?: ChatResponse; error?: string; thoughts?: Record<string, string> }

export const restoreChat = (saved: { items: ChatItem[] }): Message[] =>
  saved.items.flatMap((i): Message[] => {
    const timestamp = new Date(i.created_at);
    const answer = i.response ? toMessage(i.response) : failure(tx('请求失败：{0}', tr(i.error) || tx('未知错误')));
    return [{ role: 'user', content: i.question, timestamp }, { ...answer, thoughts: i.thoughts, timestamp }];
  });

export function applyProgress(p: ChatProgress, evt: { stage: string; agent?: string; error?: boolean; vote?: string }): void {
  if (evt.stage === 'agent_start' && evt.agent) {
    p.stage = 'agents';
    const seat = p.seats.find((a) => a.name === evt.agent);
    if (seat) seat.status = 'running';
    else p.seats.push({ name: evt.agent, status: 'running', doing: tx('阅读材料') });
  } else if (evt.stage === 'agent_done') {
    const seat = p.seats.find((a) => a.name === evt.agent);
    if (seat) Object.assign(seat, { status: evt.error ? 'error' : 'done', vote: evt.vote, doing: '' });
  } else if (evt.stage === 'sector') p.stage = 'chat';
  else if (!evt.agent) p.stage = evt.stage; // e.g. "citations" is about one role, not the run
}

/** Reads the stream until a result or an error arrives. Throws when it ends without either. */
export async function readChatStream(body: ReadableStream<Uint8Array>, live: ChatProgress): Promise<Message> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      live.heardAt = Date.now();
      buffer += decoder.decode(value, { stream: !done });
      const blocks = buffer.replace(/\r\n/g, '\n').split('\n\n');
      buffer = done ? '' : blocks.pop() ?? '';
      for (const block of blocks) {
        const event = /^event: ?(.+)$/m.exec(block)?.[1]?.trim();
        const data = [...block.matchAll(/^data: ?(.*)$/gm)].map((m) => m[1]).join('\n');
        if (!event || !data) continue;
        let payload: any;
        try {
          payload = JSON.parse(data);
        } catch {
          continue; // ping or comment
        }
        if (event === 'progress' || event === 'step') {
          live.activeAt = Date.now();
          if (event === 'step') applyActivity(live, payload);
          else applyProgress(live, payload);
        }
        else if (event === 'result') return toMessage(payload as ChatResponse);
        else if (event === 'error') return failure(tx('请求失败：{0}', tr(payload.error) || tx('未知错误')));
      }
      if (done) throw new Error(tx('连接中断，没有收到结论，请重试'));
    }
  } finally {
    void reader.cancel().catch(() => {});
  }
}

export { failure };

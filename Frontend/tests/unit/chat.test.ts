import { expect, it } from 'vitest';
import type { ChatResponse } from '../../src/types/index';
import { buildTrace, newProgress, readChatStream, toMessage, verdictOf } from '../../src/utils/chat';

const reply = (over: Partial<ChatResponse>): ChatResponse => ({ success: true, thread_id: 't', ...over });
const stream = (text: string, cut = text.length) => {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream<Uint8Array>({
    start(c) {
      c.enqueue(bytes.slice(0, cut));
      c.enqueue(bytes.slice(cut));
      c.close();
    },
  });
};

it('单角色的 JSON 结论变成决策卡，并带上引用', () => {
  const citations = { retrieved: [], cited: [], valid: [], invalid: [], valid_rate: null, used_evidence: true };
  const m = toMessage(reply({
    result: '```json\n{"decisions":[{"symbol":"AAPL","vote":"BUY","reason":"r"}]}\n```', agent_name: 'morefit', citations: { morefit: citations },
  }));
  expect(m.content).toBe('');
  expect(m.data!.decisions![0]).toMatchObject({ vote: 'BUY', citations });
});

it('单角色带结构化结论时用它，不显示后端拼好的文字', () => {
  const m = toMessage(reply({
    result: '## technical-nerd 分析 - NVDA', agent_name: 'technical-nerd',
    decision: { symbol: 'NVDA', vote: 'HOLD', reason: '震荡', confidence: 0.6, target_position_pct: 0.15 },
  }));
  expect(m.content).toBe('');
  expect(m.data!.decisions).toMatchObject([{ vote: 'HOLD', reason: '震荡' }]);
});

it('多角色结论补上角色名，最终结论两种字段都认', () => {
  const m = toMessage(reply({
    all_tool_chains: [{ agent: 'morefit', steps: [] }],
    detailed_analysis: { decisions: [{ symbol: 'A', vote: 'SELL', reason: '' }] },
    final_decision: { symbol: 'A', final_vote: 'REDUCE', target_position_pct: 0.2, confidence: 0.5, suggestion: '先降仓' },
  }));
  expect(m.data!.decisions![0]!.agent).toBe('morefit');
  expect(verdictOf(m)).toEqual({ vote: 'REDUCE', confidence: 0.5, position: 0.2, reason: '先降仓' });
});

it('澄清时给出可点的选项；失败时说明原因', () => {
  const m = toMessage(reply({ status: 'waiting_for_clarification', parse_result: { status: 'clarification_needed', clarification: { message: '哪只？', options: ['平安银行'] } } }));
  expect(m).toMatchObject({ content: '哪只？', isClarification: true, options: ['平安银行'] });
  expect(toMessage({ success: false, thread_id: '', error: '额度用完' })).toMatchObject({ failed: true, content: '请求失败：额度用完' });
});

it('分析过程包含路由和工具调用', () => {
  const trace = buildTrace(reply({
    route_info: { mode: 'single', agents: ['morefit'], reason: '问基本面', source: 'semantic' },
    agent_name: 'morefit',
    tool_chain: [{ type: 'input', content: 'q' }, { type: 'tool_call', name: 'get_stock_price', args: { symbol: 'AAPL' } }, { type: 'tool_result', content: '{"a":1}' }],
  }));
  expect(trace.map((s) => s.title)).toEqual(['交给 基本面分析', '获取股价', '工具返回结果']);
  expect(trace[1]!.text).toBe('symbol=AAPL');
});

it('流式读取：汉字被切成两半也能读出结果，进度逐条回调', async () => {
  const text = 'event: progress\r\ndata: {"stage":"agent_start","agent":"morefit"}\r\n\r\nevent: step\r\ndata: {"type":"tool","t_ms":5,"agent":"morefit","title":"检索行情","input":"{\\"symbol\\": \\"NVDA\\"}"}\r\n\r\nevent: step\r\ndata: {"type":"thought","t_ms":9,"agent":"morefit","text":"先看价格"}\r\n\r\n: ping\r\n\r\n'
    + `event: result\r\ndata: ${JSON.stringify(reply({ result: '结论' }))}\r\n\r\n`;
  const p = newProgress();
  const cut = new TextEncoder().encode(text.slice(0, text.indexOf('结'))).length + 1;
  const m = await readChatStream(stream(text, cut), p);
  expect(m.content).toBe('结论');
  expect(p).toMatchObject({ stage: 'agents', seats: [{ name: 'morefit', status: 'running', doing: '检索行情：NVDA' }], log: [{ title: '思考', detail: '先看价格' }] });
});

it('连接断了却没有结果时要报错，不能什么都不显示', async () => {
  await expect(readChatStream(stream('event: progress\ndata: {"stage":"preprocess"}\n\n'), newProgress())).rejects.toThrow('连接中断');
});

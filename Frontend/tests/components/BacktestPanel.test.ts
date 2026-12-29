import { flushPromises, mount } from '@vue/test-utils';
import { describe, expect, it, vi } from 'vitest';
import BacktestPanel from '../../src/components/BacktestPanel.vue';

const OPTIONS = {
  strategies: [
    {
      name: 'ma_cross',
      label: '均线交叉',
      description: '短均线在长均线之上时持有',
      params: [
        { name: 'fast', label: '短期均线', default: 20, min: 2, max: 120, integer: true },
        { name: 'slow', label: '长期均线', default: 60, min: 5, max: 250, integer: true },
      ],
    },
    { name: 'buy_and_hold', label: '买入持有', description: '一直持有', params: [] },
  ],
  agents: [
    { name: 'technical-nerd', description: '技术面' },
    { name: 'morefit', description: '基本面' },
  ],
  default_agents: ['technical-nerd', 'morefit'],
  model: 'm',
  model_cutoff: null,
  max_model_calls_limit: 5000,
};

const metrics = (total: number) => ({
  start: '2024-01-02', end: '2024-01-03', total_return: total, ann_return: null, ann_vol: 0.2, sharpe: 1.5,
  max_drawdown: -0.1, exposure: 0.5, annual_turnover: 2, trade_count: 1, hit_rate: null,
});
const block = (total: number) => ({
  metrics: metrics(total),
  benchmarks: { market: { label: '标普500（不含成本）', metrics: metrics(0.03) } },
});
const RESULT = {
  mode: 'agent', symbol: 'AAPL', currency: 'USD', period: { start: '2024-01-02', end: '2024-01-03' },
  ...block(0.1),
  segments: [{ key: 'contaminated', label: '模型可能已见过', ...block(0.1) }],
  notices: [{ level: 'danger', text: '不能作为预测能力的证据' }],
  trades: [{ date: '2024-01-03', signal_date: '2024-01-02', side: 'buy', shares: 7, price: 10, cost: 0.1 }],
  start_value: 10000, end_value: 11000, pnl: 1000, total_return_pct: 10, annual_return_pct: null,
  max_drawdown_pct: -10, sharpe_ratio: 1.5, total_trades: 1, win_rate_pct: null, last_signal: null,
  agent: { model_calls: 4, cache_hits: 0 },
};
const day = (n: number) => ({
  date: `2024-01-0${n + 1}`, day_number: n, close_price: 10, portfolio_value: 10000 + n, cash: 0, position_size: 0, avg_cost: 0,
});

const sse = (events: [string, unknown][]) =>
  events.map(([name, data]) => `event: ${name}\r\ndata: ${JSON.stringify(data)}\r\n\r\n`).join('');

async function setup(stream = '', options: Response = new Response(JSON.stringify(OPTIONS))) {
  const fetchMock = vi.fn(async (url: string, _init?: RequestInit) =>
    url.endsWith('/backtest-options') ? options : new Response(stream),
  );
  vi.stubGlobal('fetch', fetchMock);
  const w = mount(BacktestPanel, { global: { stubs: { BacktestCandleChart: true, EquityDots: true } } });
  await flushPromises();
  const run = async (mode = 'strategy') => {
    await w.get(`[data-mode=${mode}] form`).trigger('submit');
    await flushPromises();
    const call = fetchMock.mock.calls.filter(([url]) => url.endsWith('/backtest-stream')).pop()!;
    return JSON.parse(call[1]!.body as string);
  };
  return { w, run };
}

const agentTab = (w: ReturnType<typeof mount>) => w.findAll('.mode-btn')[1]!;

describe('BacktestPanel', () => {
  it('默认是代码策略，参数取后端给的默认值', async () => {
    const { w, run } = await setup(sse([['error', { error: '行情不可用' }]]));
    expect(w.findAll('[data-test=param]')).toHaveLength(2);
    const body = await run();
    expect(body).toMatchObject({ mode: 'strategy', strategy: 'ma_cross', params: { fast: 20, slow: 60 }, split: 'none' });
    expect(w.find('.error-message').text()).toBe('行情不可用');
    expect(w.find('[data-test=run]').attributes('disabled')).toBeUndefined();
  });

  it('切换策略时重置参数；滚动窗口隐藏手动参数', async () => {
    const { w } = await setup();
    await w.find('[data-test=split]').setValue('walk_forward');
    expect(w.findAll('[data-test=param]')).toHaveLength(0);
    await w.find('[data-test=split]').setValue('none');
    await w.find('[data-test=strategy]').setValue('buy_and_hold');
    expect(w.findAll('[data-test=param]')).toHaveLength(0);
  });

  it('Agent 模式提示截止日未配置，默认每周决策并带调用上限', async () => {
    const { w, run } = await setup(sse([['cancelled', {}]]));
    await agentTab(w).trigger('click');
    expect(w.find('[data-test=contamination-hint]').text()).toContain('模型可能已见过');
    await w.findAll('[data-test=role]')[1]!.trigger('click');
    const body = await run('agent');
    expect(body).toMatchObject({ mode: 'agent', interval: 'weekly', agents: ['technical-nerd'], max_model_calls: 100 });
    expect(w.find('.error-message').text()).toBe('回测已取消');
  });

  it('显示分段成绩、基准、提示、调用预估，图上标真实成交', async () => {
    const estimate = { decision_dates: 1, roles: 2, repeats: 1, cached_decisions: 0, minimum_calls: 4, estimated_calls: 8, limit: 100 };
    const { w, run } = await setup(
      sse([['start', { total_days: 2, estimate }], ['daily_update', day(1)], ['ping', {}], ['daily_update', day(2)], ['final_result', RESULT]]),
    );
    await run();
    const segments = w.findAll('[data-test=segment]');
    expect(segments[0]!.text()).toContain('模型可能已见过');
    expect(segments[0]!.text()).toContain('标普500');
    expect(segments[1]!.text()).toContain('全区间');
    expect(w.find('.notice.danger').text()).toContain('不能作为预测能力的证据');
    expect(w.find('[data-test=estimate]').text()).toContain('8 次模型调用');
    const chart = w.findComponent({ name: 'BacktestCandleChart' }).props() as any;
    expect(chart.bars).toHaveLength(2);
    expect(chart.trades).toEqual([expect.objectContaining({ date: '2024-01-03', side: 'buy', shares: 7 })]);
  });

  it('连接提前断开时报错，不会一直转圈', async () => {
    const { w, run } = await setup(sse([['daily_update', day(1)]]));
    await run();
    expect(w.find('.error-message').text()).toContain('回测没有完成');
    expect(w.find('[data-test=run]').attributes('disabled')).toBeUndefined();
  });

  it('选项加载失败时仍可用默认策略', async () => {
    const { w, run } = await setup(sse([['error', { error: 'x' }]]), new Response('', { status: 500 }));
    expect(w.text()).toContain('列表加载失败');
    const body = await run();
    expect(body.strategy).toBe('ma_cross');
    expect(body.agents).toBeUndefined();
  });

  it('一种模式卡住时，另一种照常可用，切回来内容还在', async () => {
    const { w } = await setup();
    const fetchMock = vi.fn((url: string, init?: RequestInit) => {
      const mode = init?.body ? JSON.parse(init.body as string).mode : '';
      if (url.endsWith('/backtest-stream') && mode === 'agent') return new Promise<Response>(() => {});
      return Promise.resolve(new Response(sse([['final_result', { ...RESULT, mode }]])));
    });
    vi.stubGlobal('fetch', fetchMock);
    await agentTab(w).trigger('click');
    await w.get('[data-mode=agent] form').trigger('submit');
    await flushPromises();
    expect(w.get('[data-mode=agent] [data-test=run]').attributes('disabled')).toBeDefined();

    await w.findAll('.mode-btn')[0]!.trigger('click');
    expect(w.get('[data-mode=strategy]').isVisible()).toBe(true);
    await w.get('[data-mode=strategy] form').trigger('submit');
    await flushPromises();
    expect(w.findAll('[data-mode=strategy] [data-test=segment]').length).toBeGreaterThan(0);
    expect(agentTab(w).text()).toContain('回测中');
  });

  it('后端不接受请求时明确报错，不会一直等', async () => {
    const { w } = await setup();
    vi.useFakeTimers();
    vi.stubGlobal('fetch', (_: string, init?: RequestInit) =>
      new Promise((_ok, fail) => init?.signal?.addEventListener('abort', () => fail(new DOMException('x', 'AbortError')))));
    await w.get('[data-mode=strategy] form').trigger('submit');
    await vi.advanceTimersByTimeAsync(21_000);
    vi.useRealTimers();
    expect(w.find('.error-message').text()).toContain('20 秒内没有接受请求');
    expect(w.find('[data-test=run]').attributes('disabled')).toBeUndefined();
  });

  it('旧版后端没有回测接口时提示重启', async () => {
    const { w } = await setup('', new Response('{"detail":"Not Found"}', { status: 404 }));
    expect(w.text()).toContain('旧版本');
  });
});

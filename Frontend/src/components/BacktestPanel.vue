<script setup lang="ts">
import { API_BASE, apiFetch } from '../utils/api';
import { agentLabel } from '../utils/agents';
import { ref, reactive, computed, onMounted, shallowReactive, shallowRef } from 'vue';
import type {
  BacktestMetrics,
  BacktestMode,
  BacktestOptions,
  BacktestRequest,
  BacktestResult,
  CallEstimate,
  DailyUpdate,
} from '../types/backtest';
import { DEFAULT_BACKTEST_CONFIG } from '../types/backtest';
import { friendlyError } from '../utils/errors';
import { voteLabel } from '../utils/chat';
import { toBars, tradesOn } from '../utils/series';
import BacktestCandleChart from './BacktestCandleChart.vue';
import EquityDots from './EquityDots.vue';

const running = ref(false);
const config = reactive<BacktestRequest>({ ...DEFAULT_BACKTEST_CONFIG, params: {}, agents: [] });
const options = ref<BacktestOptions | null>(null);
const optionsError = ref('');
const result = shallowRef<BacktestResult | null>(null);
const estimate = ref<CallEstimate | null>(null);
/** 几千天的数据，只需要数组本身响应式 */
const dailyUpdates = shallowRef<DailyUpdate[]>(shallowReactive([]));
const statusText = ref('');
const error = ref('');
const sessionId = ref('');
const progress = ref({ current: 0, total: 0 });

let abortController: AbortController | null = null;

const strategy = computed(() => options.value?.strategies.find((s) => s.name === config.strategy));

const setDefaultParams = () => {
  config.params = Object.fromEntries((strategy.value?.params ?? []).map((p) => [p.name, p.default]));
};

const daysAgo = (days: number) => new Date(Date.now() - days * 86400000).toISOString().slice(0, 10);

const setMode = (mode: BacktestMode) => {
  if (running.value || config.mode === mode) return;
  config.mode = mode;
  // Agent 回测按模型调用计费：默认只跑最近一个季度、每周决策一次
  config.interval = mode === 'agent' ? 'weekly' : 'daily';
  config.start = mode === 'agent' ? daysAgo(90) : DEFAULT_BACKTEST_CONFIG.start;
};

const toggleAgent = (name: string) => {
  config.agents = config.agents.includes(name)
    ? config.agents.filter((n) => n !== name)
    : [...config.agents, name];
};

const resetConfig = () => {
  const mode = config.mode;
  Object.assign(config, DEFAULT_BACKTEST_CONFIG, {
    params: {},
    agents: [...(options.value?.default_agents ?? [])],
  });
  setDefaultParams();
  setMode(mode);
};

onMounted(async () => {
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/backtest-options`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    options.value = (await res.json()) as BacktestOptions;
    config.agents = [...options.value.default_agents];
    setDefaultParams();
  } catch {
    optionsError.value = '策略与角色列表加载失败，将使用默认策略和默认角色';
  }
});

// ── 展示 ──
const pct = (value: number | null | undefined, decimals = 2) =>
  value === null || value === undefined ? '无' : `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(decimals)}%`;
const ratio = (value: number | null | undefined) => pct(value === null || value === undefined ? null : value * 100);
/** 不带正号：波动、仓位、占比 */
const share = (value: number | null | undefined) => ratio(value).replace('+', '');
const num = (value: number | null | undefined) => (value === null || value === undefined ? '无' : value.toFixed(2));

const METRIC_ROWS: { label: string; show: (m: BacktestMetrics) => string }[] = [
  { label: '总收益', show: (m) => ratio(m.total_return) },
  { label: '年化收益', show: (m) => ratio(m.ann_return) },
  { label: '年化波动', show: (m) => share(m.ann_vol) },
  { label: '夏普比率', show: (m) => num(m.sharpe) },
  { label: '最大回撤', show: (m) => ratio(m.max_drawdown) },
  { label: '平均仓位', show: (m) => share(m.exposure) },
  { label: '年换手（倍）', show: (m) => num(m.annual_turnover) },
  { label: '成交次数', show: (m) => String(m.trade_count ?? 0) },
];

/** 分段在前（更值得看），全区间在后 */
const tables = computed(() => {
  if (!result.value) return [];
  const { segments, metrics, benchmarks } = result.value;
  return [...segments, { key: 'all', label: '全区间', metrics, benchmarks }].map((block) => ({
    key: block.key,
    label: block.label,
    period: `${block.metrics.start ?? ''} 至 ${block.metrics.end ?? ''}`,
    columns: [
      { label: result.value!.mode === 'agent' ? 'Agent' : '策略', metrics: block.metrics },
      ...Object.values(block.benchmarks),
    ],
  }));
});

/** 回测结束才画图；中途取消时画已经跑完的部分 */
const bars = computed(() => (running.value ? [] : toBars(dailyUpdates.value)));
const shownTrades = computed(() => tradesOn(bars.value, result.value?.trades ?? []));
const startValue = computed(() => result.value?.start_value ?? dailyUpdates.value[0]?.portfolio_value ?? 1);
const isAgent = computed(() => result.value?.mode === 'agent');
const lastValue = computed(() => dailyUpdates.value[dailyUpdates.value.length - 1]?.portfolio_value);
const more = ref(false);

// ── 运行 ──
/** 处理一个 SSE 事件；返回 true 表示回测已结束 */
const handleEvent = (event: string, raw: string): boolean => {
  const data = JSON.parse(raw);
  switch (event) {
    case 'start':
      progress.value.total = data.total_days || 0;
      estimate.value = data.estimate;
      return false;
    case 'progress':
      statusText.value = data.message;
      return false;
    case 'daily_update':
      dailyUpdates.value.push(data as DailyUpdate);
      progress.value.current = data.day_number;
      return false;
    case 'final_result':
      result.value = data as BacktestResult;
      return true;
    case 'cancelled':
      error.value = '回测已取消';
      return true;
    case 'error':
      error.value = data.error || '回测出错';
      return true;
    default:
      return false; // ping
  }
};

const readStream = async (body: ReadableStream<Uint8Array>) => {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let event = '';
  let data = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) throw new Error('连接中断，回测没有完成');
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';
    for (const line of lines.map((l) => l.trim())) {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) data += line.slice(5).trim();
      else if (!line) {
        if (event && data && handleEvent(event, data)) return;
        event = data = '';
      }
    }
  }
};

const runBacktest = async () => {
  running.value = true;
  error.value = '';
  statusText.value = '';
  result.value = null;
  estimate.value = null;
  dailyUpdates.value = shallowReactive([]);
  progress.value = { current: 0, total: 0 };
  sessionId.value = `bt_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  abortController = new AbortController();
  try {
    const response = await apiFetch(`${API_BASE}/api/v1/backtest-stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...config,
        end: config.end || undefined,
        oos_start: config.oos_start || undefined,
        split: config.mode === 'strategy' ? config.split : 'none',
        agents: config.agents.length ? config.agents : undefined,
        session_id: sessionId.value,
      }),
      signal: abortController.signal,
    });
    if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
    await readStream(response.body);
  } catch (err: any) {
    error.value = err.name === 'AbortError' ? '回测已取消' : `回测失败：${friendlyError(err)}`;
  } finally {
    running.value = false;
  }
};

const cancelBacktest = async () => {
  abortController?.abort();
  try {
    await apiFetch(`${API_BASE}/api/v1/backtest-cancel`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId.value }),
    });
  } catch {
    // 断开连接后，后端同样会停止这次回测
  }
};
</script>

<template>
  <div class="view">
    <div class="pad">
      <form class="setup" @submit.prevent="runBacktest">
        <div class="flex">
          <fieldset class="seg" aria-label="回测模式" :disabled="running">
            <label class="mode-btn" @click.prevent="setMode('strategy')"><input type="radio" name="bt-mode" :checked="config.mode === 'strategy'" />代码策略</label>
            <label class="mode-btn" @click.prevent="setMode('agent')"><input type="radio" name="bt-mode" :checked="config.mode === 'agent'" />Agent</label>
          </fieldset>
          <button type="button" class="quiet small push" :disabled="running" @click="resetConfig">恢复默认设置</button>
        </div>

        <div class="form">
          <label>股票代码<input v-model="config.symbol" class="field" type="text" placeholder="AAPL、0700.HK、600519" /></label>
          <label v-if="config.mode === 'strategy'">策略
            <select v-model="config.strategy" class="field" data-test="strategy" @change="setDefaultParams">
              <option v-for="s in options?.strategies ?? []" :key="s.name" :value="s.name">{{ s.label }}</option>
              <option v-if="!options" :value="config.strategy">{{ config.strategy }}</option>
            </select>
          </label>
          <label>开始日期<input v-model="config.start" class="field" type="date" /></label>
          <label>结束日期，留空到今天<input v-model="config.end" class="field" type="date" /></label>
        </div>

        <p v-if="config.mode === 'strategy'" class="small mute">{{ strategy?.description || '固定规则，不调用模型，结果可复现' }}</p>
        <template v-else>
          <div class="seg">
            <label v-for="a in options?.agents ?? []" :key="a.name" :title="a.description">
              <input type="checkbox" data-test="role" :checked="config.agents.includes(a.name)" @click="toggleAgent(a.name)" />{{ agentLabel(a.name) }}
            </label>
          </div>
          <p class="small mute" data-test="contamination-hint">
            会调用模型并产生费用。
            <template v-if="options?.model_cutoff">{{ options.model }} 的知识截止到 {{ options.model_cutoff }}，更早的行情它可能见过，那一段成绩不能证明预测能力。</template>
            <template v-else>没有设置模型的知识截止日（BACKTEST_MODEL_CUTOFFS），整段结果都会标为“模型可能已见过”。</template>
          </p>
        </template>
        <p v-if="optionsError" class="fault">{{ optionsError }}</p>

        <details class="fold" :open="more" @toggle="more = ($event.target as HTMLDetailsElement).open">
          <summary>更多设置：资金、费用、频率{{ config.mode === 'strategy' ? '、策略参数、样本切分' : '、调用上限' }}</summary>
          <div class="form more">
            <label>初始资金，按股票所在市场的货币<input v-model.number="config.initial_cash" class="field" type="number" min="1" /></label>
            <label>决策频率
              <select v-model="config.interval" class="field"><option value="daily">每个交易日</option><option value="weekly">每周</option><option value="monthly">每月</option><option value="annually">每年</option></select>
            </label>
            <template v-if="config.mode === 'strategy'">
              <label>样本切分
                <select v-model="config.split" class="field" data-test="split"><option value="none">不切分</option><option value="holdout">样本内 / 样本外</option><option value="walk_forward">滚动窗口（自动选参）</option></select>
              </label>
              <label v-if="config.split === 'holdout'">样本外起始日，留空取后 30%<input v-model="config.oos_start" class="field" type="date" /></label>
              <label v-if="config.split === 'walk_forward'">滚动窗口段数<input v-model.number="config.folds" class="field" type="number" min="2" max="10" /></label>
              <template v-else>
                <label v-for="p in strategy?.params ?? []" :key="p.name">{{ p.label }}，{{ p.min }} 到 {{ p.max }}
                  <input v-model.number="config.params[p.name]" class="field" type="number" data-test="param" :min="p.min" :max="p.max" :step="p.integer ? 1 : 'any'" />
                </label>
              </template>
            </template>
            <template v-else>
              <label>重复次数，看模型输出的波动<input v-model.number="config.repeats" class="field" type="number" min="1" max="5" /></label>
              <label>模型调用上限<input v-model.number="config.max_model_calls" class="field" type="number" min="1" :max="options?.max_model_calls_limit" /></label>
              <label><span>最小置信度 <span class="num">{{ config.min_confidence.toFixed(1) }}</span></span><input v-model.number="config.min_confidence" type="range" min="0" max="1" step="0.1" /></label>
              <label class="tick"><input v-model="config.anonymize" type="checkbox" />对模型隐藏代码、日期和价格水平</label>
            </template>
            <label><span>手续费率 <span class="num">{{ (config.commission * 100).toFixed(2) }}%</span></span><input v-model.number="config.commission" type="range" min="0" max="0.005" step="0.0001" /></label>
            <label><span>滑点 <span class="num">{{ (config.slippage * 100).toFixed(2) }}%</span></span><input v-model.number="config.slippage" type="range" min="0" max="0.002" step="0.0001" /></label>
            <label><span>仓位上限 <span class="num">{{ (config.position_cap * 100).toFixed(0) }}%</span></span><input v-model.number="config.position_cap" type="range" min="0" max="1" step="0.05" /></label>
            <label><span>再平衡阈值 <span class="num">{{ (config.rebalance_threshold * 100).toFixed(1) }}%</span></span><input v-model.number="config.rebalance_threshold" type="range" min="0" max="0.1" step="0.01" /></label>
          </div>
        </details>

        <div class="flex">
          <button type="submit" class="btn main" :disabled="running || !config.symbol.trim() || !config.start" data-test="run">{{ running ? '回测中' : '运行回测' }}</button>
          <button v-if="running" type="button" class="btn" @click="cancelBacktest">取消</button>
          <span v-if="running" class="flex mute" role="status"><i class="dot run" />{{ statusText || (progress.total ? `${progress.current} / ${progress.total} 个交易日` : '正在取行情') }}<template v-if="lastValue">，资金 {{ lastValue.toFixed(0) }}</template></span>
        </div>
        <span v-if="running" class="track" aria-hidden="true"><i v-for="n in 40" :key="n" class="dot" :class="progress.total && n <= (progress.current / progress.total) * 40 ? 'on' : 'off'" /></span>
        <p v-if="estimate" class="small mute" data-test="estimate">
          {{ estimate.decision_dates }} 个决策日 × {{ estimate.roles }} 个角色 × {{ estimate.repeats }} 次，预计约 {{ estimate.estimated_calls }} 次模型调用，上限 {{ estimate.limit }}，已缓存 {{ estimate.cached_decisions }} 个决策
        </p>
        <p v-if="error" class="fault error-message" role="alert">{{ error }}</p>
      </form>

      <section v-if="result" class="head">
        <p class="mute">{{ result.symbol }}，{{ result.period.start }} 至 {{ result.period.end }}</p>
        <h1>{{ pct(result.total_return_pct) }}</h1>
        <p>{{ result.start_value.toFixed(0) }} 变成 {{ result.end_value.toFixed(0) }} {{ result.currency }}，成交 {{ result.total_trades }} 次，最大回撤 {{ pct(result.max_drawdown_pct) }}</p>
        <p v-for="n in result.notices" :key="n.text" class="notice small" :class="[n.level, n.level === 'info' ? 'mute' : 'fault']">{{ n.text }}</p>
      </section>

      <section v-if="bars.length > 1">
        <h3>净值{{ result ? '' : '（只有已跑完的部分）' }}</h3>
        <EquityDots :days="dailyUpdates" :start-value="startValue" :agent="isAgent" />
      </section>
      <section v-if="bars.length > 1">
        <h3>价格与成交</h3>
        <BacktestCandleChart :bars="bars" :trades="shownTrades" />
      </section>

      <template v-if="result">
        <section v-for="t in tables" :key="t.key" :class="t.key" data-test="segment">
          <h3>{{ t.label }}<span class="small mute">{{ t.period }}</span></h3>
          <div class="scroll-x"><table class="grid-table">
            <thead><tr><th /><th v-for="c in t.columns" :key="c.label" class="r">{{ c.label }}</th></tr></thead>
            <tbody><tr v-for="row in METRIC_ROWS" :key="row.label"><th>{{ row.label }}</th><td v-for="c in t.columns" :key="c.label" class="r num">{{ row.show(c.metrics) }}</td></tr></tbody>
          </table></div>
        </section>

        <section v-if="result.walk_forward">
          <h3>滚动窗口<span class="small mute">每段从 {{ result.walk_forward.trials }} 组参数里选训练期夏普最高的</span></h3>
          <div class="scroll-x"><table class="grid-table">
            <thead><tr><th>测试区间</th><th>选中参数</th><th class="r">训练夏普</th><th class="r">测试夏普</th><th class="r">测试收益</th></tr></thead>
            <tbody><tr v-for="f in result.walk_forward.folds" :key="f.test.start">
              <th>{{ f.test.start }} 至 {{ f.test.end }}</th><td>{{ Object.entries(f.params).map(([k, v]) => `${k}=${v}`).join(', ') }}</td>
              <td class="r num">{{ num(f.train_sharpe) }}</td><td class="r num">{{ num(f.test_sharpe) }}</td><td class="r num">{{ ratio(f.test_return) }}</td>
            </tr></tbody>
          </table></div>
        </section>

        <p v-if="result.agent" class="small mute">
          调用模型 {{ result.agent.model_calls }} 次，命中缓存 {{ result.agent.cache_hits }} 次。<template v-if="result.variance">重复 {{ result.variance.runs }} 次：平均收益 {{ ratio(result.variance.mean) }}，标准差 {{ share(result.variance.stdev) }}，投票一致率 {{ share(result.variance.vote_agreement) }}。</template>
        </p>
        <p v-if="result.last_signal" class="last">最后一次信号：{{ voteLabel(result.last_signal.vote) }}，目标仓位 {{ (result.last_signal.target_position_pct * 100).toFixed(0) }}%<template v-if="isAgent">，置信度 {{ (result.last_signal.confidence * 100).toFixed(0) }}%</template></p>

        <details v-if="result.trades.length" class="fold">
          <summary>成交记录，{{ result.trades.length }} 笔</summary>
          <div class="scroll-x deals"><table class="grid-table">
            <thead><tr><th>日期</th><th>方向</th><th class="r">股数</th><th class="r">价格</th><th class="r">费用</th></tr></thead>
            <tbody><tr v-for="(t, i) in result.trades" :key="i" :title="t.reason"><td>{{ t.date }}</td><td>{{ t.side === 'buy' ? '买入' : '卖出' }}</td><td class="r num">{{ t.shares }}</td><td class="r num">{{ t.price.toFixed(2) }}</td><td class="r num">{{ t.cost.toFixed(2) }}</td></tr></tbody>
          </table></div>
        </details>
      </template>
    </div>
  </div>
</template>

<style scoped>
.setup { display: flex; flex-direction: column; gap: 16px; }
.form { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px 20px; }
.form label:not(.tick) { display: flex; flex-direction: column; gap: 6px; font-size: 13px; }
.form :is(input, select):not([type="checkbox"]) { width: 100%; font-size: 15px; }
.more { padding: 16px 0 8px; }
.fold { border-top: 1px solid var(--line); }
.track { display: flex; gap: 6px; flex-wrap: wrap; }
section { margin-top: 40px; }
h3 { margin-bottom: 12px; }
h3 span { margin-left: 12px; font-weight: 400; }
.head h1 { margin: 2px 0 6px; }
.notice { margin-top: 10px; }
.last { margin: 20px 0; }
.deals { max-height: 360px; overflow: auto; }
</style>

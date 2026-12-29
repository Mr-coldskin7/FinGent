<script setup lang="ts">
import { API_BASE, apiFetch } from '../utils/api';
import { agentLabel } from '../utils/agents';
import { ref, reactive, computed, onMounted } from 'vue';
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
import BacktestCandleChart from './BacktestCandleChart.vue';

const running = ref(false);
const config = reactive<BacktestRequest>({ ...DEFAULT_BACKTEST_CONFIG, params: {}, agents: [] });
const options = ref<BacktestOptions | null>(null);
const optionsError = ref('');
const result = ref<BacktestResult | null>(null);
const estimate = ref<CallEstimate | null>(null);
const dailyUpdates = ref<DailyUpdate[]>([]);
const statusText = ref('');
const error = ref('');
const sessionId = ref('');
const chartData = ref<any>(null);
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
  value === null || value === undefined ? '-' : `${value > 0 ? '+' : ''}${value.toFixed(decimals)}%`;
const ratio = (value: number | null | undefined) => pct(value === null || value === undefined ? null : value * 100);
/** 不带正号：波动、仓位、占比 */
const share = (value: number | null | undefined) => ratio(value).replace('+', '');
const num = (value: number | null | undefined) => (value === null || value === undefined ? '-' : value.toFixed(2));

const METRIC_ROWS: { label: string; show: (m: BacktestMetrics) => string }[] = [
  { label: '总收益', show: (m) => ratio(m.total_return) },
  { label: '年化收益', show: (m) => ratio(m.ann_return) },
  { label: '年化波动', show: (m) => share(m.ann_vol) },
  { label: '夏普比率', show: (m) => num(m.sharpe) },
  { label: '最大回撤', show: (m) => ratio(m.max_drawdown) },
  { label: '平均仓位', show: (m) => share(m.exposure) },
  { label: '年换手（倍）', show: (m) => num(m.annual_turnover) },
  { label: '成交次数', show: (m) => String(m.trade_count ?? '-') },
];

/** 分段在前（更值得看），全区间在后 */
const tables = computed(() => {
  if (!result.value) return [];
  const { segments, metrics, benchmarks } = result.value;
  return [...segments, { key: 'all', label: '全区间', metrics, benchmarks }].map((block) => ({
    key: block.key,
    label: block.label,
    period: `${block.metrics.start ?? '-'} ~ ${block.metrics.end ?? '-'}`,
    columns: [
      { label: result.value!.mode === 'agent' ? 'Agent' : '策略', metrics: block.metrics },
      ...Object.values(block.benchmarks),
    ],
  }));
});

const buildChart = () => {
  if (!dailyUpdates.value.length) return null;
  const first = dailyUpdates.value[0]!;
  const last = dailyUpdates.value[dailyUpdates.value.length - 1]!;
  const trades = result.value?.trades ?? [];
  const initial = result.value?.start_value ?? first.portfolio_value;
  return {
    symbol: result.value?.symbol ?? config.symbol,
    candles: dailyUpdates.value.map((u) => ({
      time: u.date,
      open: u.open_price ?? u.close_price,
      high: u.high_price ?? u.close_price,
      low: u.low_price ?? u.close_price,
      close: u.close_price,
      volume: u.volume ?? 0,
    })),
    // 标记的是真实成交（次日开盘），不是信号日
    trade_markers: trades.map((t) => ({
      time: t.date,
      type: t.side,
      price: t.price,
      size: t.shares,
      reason: t.reason,
    })),
    statistics: {
      initial_value: initial,
      final_value: last.portfolio_value,
      return_pct: (last.portfolio_value / initial - 1) * 100,
      total_trades: trades.length,
      buy_count: trades.filter((t) => t.side === 'buy').length,
      sell_count: trades.filter((t) => t.side === 'sell').length,
    },
  };
};

const curve = computed(() => {
  const values = dailyUpdates.value.map((u) => u.portfolio_value);
  const low = Math.min(...values);
  const span = Math.max(...values) - low || 1;
  const steps = Math.max(values.length - 1, 1);
  return values.map((v, i) => `${((i / steps) * 100).toFixed(2)},${(100 - ((v - low) / span) * 100).toFixed(2)}`).join(' ');
});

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
  dailyUpdates.value = [];
  chartData.value = null;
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
    error.value = err.name === 'AbortError' ? '回测已取消' : `回测失败：${err.message}`;
  } finally {
    running.value = false;
    chartData.value = buildChart();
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
  <div class="backtest-panel">
    <div class="panel-header">
      <h2 class="panel-title">策略回测</h2>
      <p class="panel-desc">收盘后决策，次日开盘成交；决策时只能看到当天及以前的数据</p>
    </div>

    <div class="panel-content">
      <div class="config-section">
        <div class="mode-switch" role="tablist" aria-label="回测模式">
          <button
            type="button" role="tab" class="mode-btn" :class="{ active: config.mode === 'strategy' }"
            :aria-selected="config.mode === 'strategy'" :disabled="running" @click="setMode('strategy')"
          >
            代码策略
          </button>
          <button
            type="button" role="tab" class="mode-btn" :class="{ active: config.mode === 'agent' }"
            :aria-selected="config.mode === 'agent'" :disabled="running" @click="setMode('agent')"
          >
            Agent
          </button>
          <button type="button" class="quick-btn reset" :disabled="running" @click="resetConfig">重置</button>
        </div>
        <p v-if="config.mode === 'strategy'" class="hint">
          {{ strategy?.description || '固定规则，不调用模型，结果可复现' }}
        </p>
        <p v-else class="hint warn" data-test="contamination-hint">
          会调用模型并产生费用。
          <template v-if="options?.model_cutoff">
            {{ options.model }} 的知识截止日是 {{ options.model_cutoff }}，此前的行情模型可能见过，那一段成绩不能证明预测能力。
          </template>
          <template v-else>
            模型知识截止日未配置（BACKTEST_MODEL_CUTOFFS），整段结果都会标为「模型可能已见过」。
          </template>
        </p>
        <p v-if="optionsError" class="hint warn">{{ optionsError }}</p>

        <div class="form-grid">
          <div class="form-group">
            <label>股票代码</label>
            <input v-model="config.symbol" type="text" placeholder="如: AAPL、0700.HK、600519" class="form-input" />
          </div>

          <div class="form-group">
            <label>初始资金（按标的所在市场的货币）</label>
            <input v-model.number="config.initial_cash" type="number" class="form-input" />
          </div>

          <div class="form-group">
            <label>开始日期</label>
            <input v-model="config.start" type="date" class="form-input" />
          </div>

          <div class="form-group">
            <label>结束日期 (可选)</label>
            <input v-model="config.end" type="date" class="form-input" />
          </div>

          <div class="form-group">
            <label>决策频率</label>
            <select v-model="config.interval" class="form-input">
              <option value="daily">每个交易日</option>
              <option value="weekly">每周</option>
              <option value="monthly">每月</option>
              <option value="annually">每年</option>
            </select>
          </div>

          <template v-if="config.mode === 'strategy'">
            <div class="form-group">
              <label>策略</label>
              <select v-model="config.strategy" class="form-input" data-test="strategy" @change="setDefaultParams">
                <option v-for="s in options?.strategies ?? []" :key="s.name" :value="s.name">{{ s.label }}</option>
                <option v-if="!options" :value="config.strategy">{{ config.strategy }}</option>
              </select>
            </div>
            <div class="form-group">
              <label>样本切分</label>
              <select v-model="config.split" class="form-input" data-test="split">
                <option value="none">不切分</option>
                <option value="holdout">样本内 / 样本外</option>
                <option value="walk_forward">滚动窗口（自动选参）</option>
              </select>
            </div>
            <div v-if="config.split === 'holdout'" class="form-group">
              <label>样本外起始日（留空取后 30%）</label>
              <input v-model="config.oos_start" type="date" class="form-input" />
            </div>
            <div v-if="config.split === 'walk_forward'" class="form-group">
              <label>滚动窗口段数</label>
              <input v-model.number="config.folds" type="number" min="2" max="10" class="form-input" />
            </div>
            <template v-else>
              <div v-for="p in strategy?.params ?? []" :key="p.name" class="form-group">
                <label>{{ p.label }}（{{ p.min }} ~ {{ p.max }}）</label>
                <input
                  v-model.number="config.params[p.name]" type="number" class="form-input" data-test="param"
                  :min="p.min" :max="p.max" :step="p.integer ? 1 : 'any'"
                />
              </div>
            </template>
          </template>

          <template v-else>
            <div class="form-group">
              <label>重复次数（看模型输出的波动）</label>
              <input v-model.number="config.repeats" type="number" min="1" max="5" class="form-input" />
            </div>
            <div class="form-group">
              <label>模型调用上限</label>
              <input
                v-model.number="config.max_model_calls" type="number" min="1"
                :max="options?.max_model_calls_limit" class="form-input"
              />
            </div>
            <div class="form-group">
              <label>参与角色</label>
              <div class="chips">
                <button
                  v-for="a in options?.agents ?? []" :key="a.name" type="button" class="chip" data-test="role"
                  :class="{ active: config.agents.includes(a.name) }" :title="a.description" @click="toggleAgent(a.name)"
                >
                  {{ agentLabel(a.name) }}
                </button>
              </div>
            </div>
            <div class="form-group">
              <label>匿名模式</label>
              <label class="check">
                <input v-model="config.anonymize" type="checkbox" />
                隐藏代码、日期和价格水平
              </label>
            </div>
            <div class="form-group">
              <label>最小置信度 ({{ config.min_confidence.toFixed(1) }})</label>
              <input v-model.number="config.min_confidence" type="range" min="0" max="1" step="0.1" class="form-range" />
            </div>
          </template>

          <div class="form-group">
            <label>手续费率 ({{ (config.commission * 100).toFixed(2) + '%' }})</label>
            <input v-model.number="config.commission" type="range" min="0" max="0.005" step="0.0001" class="form-range" />
          </div>

          <div class="form-group">
            <label>滑点 ({{ (config.slippage * 100).toFixed(2) + '%' }})</label>
            <input v-model.number="config.slippage" type="range" min="0" max="0.002" step="0.0001" class="form-range" />
          </div>

          <div class="form-group">
            <label>仓位上限 ({{ (config.position_cap * 100).toFixed(0) + '%' }})</label>
            <input v-model.number="config.position_cap" type="range" min="0" max="1" step="0.05" class="form-range" />
          </div>

          <div class="form-group">
            <label>再平衡阈值 ({{ (config.rebalance_threshold * 100).toFixed(1) + '%' }})</label>
            <input v-model.number="config.rebalance_threshold" type="range" min="0" max="0.1" step="0.01" class="form-range" />
          </div>
        </div>

        <div v-if="running" class="streaming-progress">
          <div class="progress-header">
            <span class="progress-text">{{ statusText || `正在回测: ${progress.current} / ${progress.total} 天` }}</span>
            <span v-if="dailyUpdates.length" class="progress-value">
              资金: {{ dailyUpdates[dailyUpdates.length - 1]!.portfolio_value.toFixed(0) }}
            </span>
          </div>
          <div class="progress-bar">
            <div
              class="progress-fill"
              :style="{ width: progress.total ? `${(progress.current / progress.total) * 100}%` : '0%' }"
            />
          </div>
        </div>
        <p v-if="estimate" class="hint" data-test="estimate">
          {{ estimate.decision_dates }} 个决策日 × {{ estimate.roles }} 个角色 × {{ estimate.repeats }} 次，预计约
          {{ estimate.estimated_calls }} 次模型调用（上限 {{ estimate.limit }}，已缓存 {{ estimate.cached_decisions }} 个决策）
        </p>

        <div class="action-buttons">
          <button class="btn btn-primary" :disabled="running" data-test="run" @click="runBacktest">
            {{ running ? '回测中…' : '运行回测' }}
          </button>
          <button v-if="running" class="btn btn-cancel" @click="cancelBacktest">取消回测</button>
        </div>

        <div v-if="error" class="error-message">{{ error }}</div>
      </div>

      <ul v-if="result?.notices.length" class="notices">
        <li v-for="n in result.notices" :key="n.text" class="notice" :class="n.level">{{ n.text }}</li>
      </ul>

      <BacktestCandleChart :data="chartData" :loading="false" />

      <div v-if="result" class="results-section">
        <h3 class="section-title">回测结果</h3>

        <div class="summary-cards">
          <div class="summary-card profit">
            <div class="card-label">总收益</div>
            <div class="card-value" :class="result.total_return_pct > 0 ? 'positive' : 'negative'">
              {{ pct(result.total_return_pct) }}
            </div>
            <div class="card-sub">{{ result.pnl.toFixed(0) }} {{ result.currency }}</div>
          </div>
          <div class="summary-card">
            <div class="card-label">年化收益</div>
            <div class="card-value" :class="(result.annual_return_pct ?? 0) > 0 ? 'positive' : 'negative'">
              {{ pct(result.annual_return_pct) }}
            </div>
          </div>
          <div class="summary-card">
            <div class="card-label">最大回撤</div>
            <div class="card-value negative">{{ pct(result.max_drawdown_pct) }}</div>
          </div>
          <div class="summary-card">
            <div class="card-label">夏普比率</div>
            <div class="card-value">{{ num(result.sharpe_ratio) }}</div>
          </div>
          <div class="summary-card">
            <div class="card-label">成交次数</div>
            <div class="card-value">{{ result.total_trades }}</div>
            <div class="card-sub">卖出盈利占比 {{ share(result.metrics.hit_rate) }}</div>
          </div>
          <div class="summary-card">
            <div class="card-label">最终资金</div>
            <div class="card-value">{{ result.end_value.toFixed(0) }}</div>
            <div class="card-sub">初始 {{ result.start_value.toFixed(0) }}</div>
          </div>
        </div>

        <div v-for="t in tables" :key="t.key" class="compare" :class="t.key" data-test="segment">
          <h4 class="curve-title">{{ t.label }}（{{ t.period }}）</h4>
          <table class="compare-table">
            <thead>
              <tr>
                <th></th>
                <th v-for="c in t.columns" :key="c.label">{{ c.label }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in METRIC_ROWS" :key="row.label">
                <th>{{ row.label }}</th>
                <td v-for="c in t.columns" :key="c.label">{{ row.show(c.metrics) }}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div v-if="result.walk_forward" class="compare">
          <h4 class="curve-title">滚动窗口（每段从 {{ result.walk_forward.trials }} 组参数中选训练夏普最高的）</h4>
          <table class="compare-table">
            <thead>
              <tr><th>测试区间</th><th>选中参数</th><th>训练夏普</th><th>测试夏普</th><th>测试收益</th></tr>
            </thead>
            <tbody>
              <tr v-for="f in result.walk_forward.folds" :key="f.test.start">
                <th>{{ f.test.start }} ~ {{ f.test.end }}</th>
                <td>{{ Object.entries(f.params).map(([k, v]) => `${k}=${v}`).join(', ') }}</td>
                <td>{{ num(f.train_sharpe) }}</td>
                <td>{{ num(f.test_sharpe) }}</td>
                <td>{{ ratio(f.test_return) }}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <p v-if="result.agent" class="hint">
          实际调用模型 {{ result.agent.model_calls }} 次，命中缓存 {{ result.agent.cache_hits }} 次。
          <template v-if="result.variance">
            重复 {{ result.variance.runs }} 次：平均收益 {{ ratio(result.variance.mean) }}，标准差
            {{ share(result.variance.stdev) }}，投票一致率 {{ share(result.variance.vote_agreement) }}。
          </template>
        </p>

        <div v-if="result.last_signal" class="signal-card">
          <div class="signal-header">最后交易信号</div>
          <div class="signal-content">
            <span class="signal-vote" :class="result.last_signal.vote.toLowerCase()">{{ result.last_signal.vote }}</span>
            <span v-if="result.mode === 'agent'" class="signal-confidence">
              置信度: {{ (result.last_signal.confidence * 100).toFixed(0) }}%
            </span>
            <span class="signal-position">目标仓位: {{ (result.last_signal.target_position_pct * 100).toFixed(0) }}%</span>
          </div>
        </div>

        <div v-if="dailyUpdates.length" class="equity-curve">
          <h4 class="curve-title">权益曲线 ({{ dailyUpdates.length }}个交易日)</h4>
          <svg class="curve-svg" viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label="权益曲线">
            <polyline :points="curve" fill="none" stroke="#f5a524" stroke-width="1.5" vector-effect="non-scaling-stroke" />
          </svg>
          <div class="curve-labels">
            <span>{{ dailyUpdates[0]!.date }}</span>
            <span>{{ dailyUpdates[dailyUpdates.length - 1]!.date }}</span>
          </div>
        </div>
      </div>

      <div v-if="result?.trades.length" class="updates-section">
        <h3 class="section-title">成交记录 ({{ result.trades.length }}笔)</h3>
        <div class="updates-scroll">
          <div v-for="(t, i) in result.trades" :key="i" class="update-item" :title="t.reason">
            <div class="update-date">{{ t.date }}</div>
            <div class="update-signal" :class="t.side">{{ t.side === 'buy' ? '买入' : '卖出' }}</div>
            <div class="update-price">{{ t.shares }} 股 @ {{ t.price.toFixed(2) }}</div>
            <div class="update-value">成本 {{ t.cost.toFixed(2) }}</div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.backtest-panel {
  padding: 1.5rem;
  max-width: 1200px;
  margin: 0 auto;
}

.panel-header {
  margin-bottom: 1.5rem;
}

.panel-title {
  font-size: 1.5rem;
  font-weight: 600;
  color: rgba(255,255,255,0.9);
  margin-bottom: 0.5rem;
}

.panel-desc {
  color: rgba(255,255,255,0.5);
  font-size: 0.875rem;
}

.panel-content {
  display: flex;
  flex-direction: column;
  gap: 1.5rem;
}

.config-section {
  background: rgba(11,11,12,0.92);
  border: 1px solid rgba(255,255,255,0.06);
  border-radius: 1rem;
  padding: 1.25rem;
}

.section-title {
  font-size: 1rem;
  font-weight: 600;
  color: rgba(255,255,255,0.85);
  margin-bottom: 1rem;
}



.quick-btn {
  padding: 0.375rem 0.75rem;
  background: rgba(245,165,36,0.08);
  border: 1px solid rgba(245,165,36,0.2);
  border-radius: 0.5rem;
  color: #f5a524;
  font-size: 0.8125rem;
  cursor: pointer;
  transition: all 0.2s;
}

.quick-btn:hover {
  background: rgba(245,165,36,0.25);
}

.quick-btn.reset {
  background: rgba(255,255,255,0.03);
  border-color: rgba(255,255,255,0.1);
  color: rgba(255,255,255,0.55);
}

.form-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 1rem;
  margin-bottom: 1.25rem;
}

.form-group {
  display: flex;
  flex-direction: column;
  gap: 0.375rem;
}

.form-group label {
  font-size: 0.8125rem;
  color: rgba(255,255,255,0.6);
}

.form-input {
  padding: 0.625rem 0.875rem;
  background: rgba(11,11,12,0.92);
  border: 1px solid rgba(255,255,255,0.1);
  border-radius: 0.5rem;
  color: rgba(255,255,255,0.85);
  font-size: 0.875rem;
  outline: none;
  transition: all 0.2s;
}

.form-input:focus {
  border-color: rgba(245,165,36,0.5);
}

.form-range {
  -webkit-appearance: none;
  height: 4px;
  background: rgba(255,255,255,0.08);
  border-radius: 2px;
  outline: none;
}

.form-range::-webkit-slider-thumb {
  -webkit-appearance: none;
  width: 16px;
  height: 16px;
  background: #fbbf24;
  border-radius: 50%;
  cursor: pointer;
}

.action-buttons {
  display: flex;
  gap: 0.75rem;
  flex-wrap: wrap;
}

.btn {
  padding: 0.75rem 1.5rem;
  border-radius: 0.625rem;
  font-size: 0.9375rem;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s;
  border: none;
}

.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.btn-primary {
  background: linear-gradient(135deg, #f5a524 0%, #f5a524 100%);
  color: #0a0a0a;
}

.btn-primary:hover:not(:disabled) {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(245,165,36,0.3);
}

.btn-secondary {
  background: rgba(255,255,255,0.05);
  color: rgba(255,255,255,0.8);
  border: 1px solid rgba(255,255,255,0.1);
}

.btn-secondary:hover:not(:disabled) {
  background: rgba(255,255,255,0.08);
}

.btn-cancel {
  background: rgba(239, 68, 68, 0.15);
  color: #ff4d4f;
  border: 1px solid rgba(239, 68, 68, 0.3);
  animation: pulse 2s infinite;
}

.btn-cancel:hover {
  background: rgba(239, 68, 68, 0.25);
}

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.8; }
}

.streaming-progress {
  margin-bottom: 1rem;
  padding: 0.875rem 1rem;
  background: rgba(245,165,36,0.06);
  border: 1px solid rgba(245,165,36,0.2);
  border-radius: 0.75rem;
}

.progress-header {
  display: flex;
  justify-content: space-between;
  margin-bottom: 0.625rem;
  font-size: 0.875rem;
}

.progress-text {
  color: #f5a524;
  font-weight: 500;
}

.progress-value {
  color: rgba(255,255,255,0.65);
}

.progress-bar {
  height: 6px;
  background: rgba(255,255,255,0.08);
  border-radius: 3px;
  overflow: hidden;
}

.progress-fill {
  height: 100%;
  background: linear-gradient(90deg, #f5a524, #fcd34d);
  border-radius: 3px;
  transition: width 0.3s ease;
}

.error-message {
  margin-top: 1rem;
  padding: 0.875rem 1rem;
  background: rgba(239, 68, 68, 0.06);
  border: 1px solid rgba(239, 68, 68, 0.2);
  border-radius: 0.5rem;
  color: #ff4d4f;
  font-size: 0.875rem;
}

.results-section {
  background: rgba(11,11,12,0.92);
  border: 1px solid rgba(255,255,255,0.06);
  border-radius: 1rem;
  padding: 1.25rem;
}

.summary-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: 0.875rem;
  margin-bottom: 1.25rem;
}

.summary-card {
  background: rgba(255,255,255,0.02);
  border: 1px solid rgba(255,255,255,0.05);
  border-radius: 0.75rem;
  padding: 1rem;
  text-align: center;
}

.summary-card.profit {
  background: linear-gradient(135deg, rgba(245,165,36,0.08) 0%, rgba(245,165,36,0.05) 100%);
  border-color: rgba(245,165,36,0.2);
}

.card-label {
  font-size: 0.75rem;
  color: rgba(255,255,255,0.5);
  margin-bottom: 0.5rem;
}

.card-value {
  font-size: 1.5rem;
  font-weight: 600;
  color: rgba(255,255,255,0.9);
}

.card-value.positive {
  color: #34d399;
}

.card-value.negative {
  color: #f87171;
}

.card-sub {
  font-size: 0.75rem;
  color: rgba(255,255,255,0.45);
  margin-top: 0.25rem;
}

.signal-card {
  background: rgba(255,255,255,0.02);
  border: 1px solid rgba(255,255,255,0.05);
  border-radius: 0.75rem;
  padding: 1rem;
  margin-bottom: 1.25rem;
}

.signal-header {
  font-size: 0.8125rem;
  color: rgba(255,255,255,0.5);
  margin-bottom: 0.625rem;
}

.signal-content {
  display: flex;
  align-items: center;
  gap: 1rem;
  flex-wrap: wrap;
}

.signal-vote {
  padding: 0.375rem 0.875rem;
  border-radius: 9999px;
  font-size: 0.875rem;
  font-weight: 600;
}

.signal-vote.buy,
.signal-vote.strong_buy {
  background: rgba(52, 211, 153, 0.15);
  color: #34d399;
}

.signal-vote.sell,
.signal-vote.strong_sell {
  background: rgba(248, 113, 113, 0.15);
  color: #f87171;
}

.signal-vote.hold {
  background: rgba(251, 191, 36, 0.15);
  color: #fbbf24;
}

.signal-confidence,
.signal-position {
  font-size: 0.875rem;
  color: rgba(255,255,255,0.65);
}

.equity-curve {
  margin-top: 1rem;
}

.curve-title {
  font-size: 0.875rem;
  color: rgba(255,255,255,0.6);
  margin-bottom: 0.75rem;
}





.curve-labels {
  display: flex;
  justify-content: space-between;
  margin-top: 0.5rem;
  font-size: 0.6875rem;
  color: rgba(255,255,255,0.4);
}

.updates-section {
  background: rgba(11,11,12,0.92);
  border: 1px solid rgba(255,255,255,0.06);
  border-radius: 1rem;
  padding: 1.25rem;
}

.updates-scroll {
  max-height: 300px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.update-item {
  display: grid;
  grid-template-columns: 100px 80px 100px 80px;
  gap: 1rem;
  padding: 0.625rem 0.875rem;
  background: rgba(255,255,255,0.02);
  border-radius: 0.5rem;
  align-items: center;
  font-size: 0.8125rem;
}

.update-date {
  color: rgba(255,255,255,0.55);
}

.update-price,
.update-value {
  color: rgba(255,255,255,0.75);
}

.update-signal {
  padding: 0.25rem 0.5rem;
  border-radius: 0.25rem;
  font-size: 0.6875rem;
  font-weight: 600;
  text-align: center;
}

.update-signal.buy,
.update-signal.strong_buy {
  background: rgba(52, 211, 153, 0.15);
  color: #34d399;
}

.update-signal.sell,
.update-signal.strong_sell {
  background: rgba(248, 113, 113, 0.15);
  color: #f87171;
}

.update-signal.hold {
  background: rgba(251, 191, 36, 0.15);
  color: #fbbf24;
}

.mode-switch {
  display: flex;
  gap: 0.5rem;
  align-items: center;
  margin-bottom: 0.75rem;
}

.mode-btn,
.chip {
  padding: 0.5rem 1rem;
  border: 1px solid rgba(255,255,255,0.1);
  border-radius: 0.5rem;
  background: rgba(255,255,255,0.03);
  color: rgba(255,255,255,0.6);
  cursor: pointer;
}

.chip {
  padding: 0.25rem 0.625rem;
  font-size: 0.8125rem;
}

.mode-btn.active,
.chip.active {
  border-color: #f5a524;
  background: rgba(245,165,36,0.15);
  color: #f5a524;
}

.mode-switch .reset {
  margin-left: auto;
}

.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.375rem;
}

.check {
  display: flex;
  align-items: center;
  gap: 0.5rem;
}

.hint {
  margin-bottom: 1rem;
  font-size: 0.8125rem;
  line-height: 1.6;
  color: rgba(255,255,255,0.55);
}

.hint.warn {
  color: #fbbf24;
}

.notices {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  margin: 0;
  padding: 0;
  list-style: none;
}

.notice {
  padding: 0.625rem 0.875rem;
  border-left: 3px solid rgba(255,255,255,0.25);
  border-radius: 0.375rem;
  background: rgba(255,255,255,0.03);
  font-size: 0.8125rem;
  line-height: 1.6;
  color: rgba(255,255,255,0.7);
}

.notice.warning {
  border-color: #fbbf24;
}

.notice.danger {
  border-color: #ff4d4f;
  background: rgba(255,77,79,0.08);
  color: rgba(255,255,255,0.9);
}

.compare {
  margin-bottom: 1.25rem;
  overflow-x: auto;
}

.compare-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.8125rem;
  color: rgba(255,255,255,0.8);
}

.compare-table th,
.compare-table td {
  padding: 0.375rem 0.625rem;
  border-bottom: 1px solid rgba(255,255,255,0.05);
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.compare-table th {
  font-weight: 500;
  color: rgba(255,255,255,0.5);
}

.compare-table th:first-child {
  text-align: left;
}

.curve-svg {
  display: block;
  width: 100%;
  height: 160px;
}
</style>

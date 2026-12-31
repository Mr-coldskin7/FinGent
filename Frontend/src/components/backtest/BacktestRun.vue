<script setup lang="ts">
import { lang, tr, tx } from '../../utils/i18n';
import { API_BASE, apiFetch } from '../../utils/api';
import { agentLabel } from '../../utils/agents';
import { ref, reactive, computed, onMounted, watch, shallowReactive, shallowRef } from 'vue';
import type {
  BacktestMetrics,
  BacktestMode,
  BacktestOptions,
  BacktestRequest,
  BacktestResult,
  CallEstimate,
  DailyUpdate,
  OwnStrategy,
} from '../../types/backtest';
import { DEFAULT_BACKTEST_CONFIG } from '../../types/backtest';
import { getSaved, listSaved, localTime, removeSaved, type Saved } from '../../utils/history';
import { friendlyError, httpError } from '../../utils/errors';
import { trend } from '../../utils/theme';
import { voteLabel } from '../../utils/chat';
import { toBars, tradesOn } from '../../utils/series';
import BacktestCandleChart from '../BacktestCandleChart.vue';
import EquityDots from '../EquityDots.vue';
import { call, loadAgents } from '../../utils/studio';
import NewRole from './NewRole.vue';
import StrategyDialog from './StrategyDialog.vue';

/** 一种回测模式的表单、运行和结果。两种模式各有一份，互不影响。 */
const props = defineProps<{ mode: BacktestMode; options: BacktestOptions | null }>();
const emit = defineEmits<{ strategies: [] }>();
const running = defineModel<boolean>('running', { required: true });
const daysAgo = (days: number) => new Date(Date.now() - days * 86400000).toISOString().slice(0, 10);
const defaults = (): BacktestRequest => ({
  ...DEFAULT_BACKTEST_CONFIG,
  mode: props.mode,
  params: {},
  agents: [...(props.options?.default_agents ?? [])],
  // Agent 回测按模型调用计费：默认只跑最近一个季度、每周决策一次
  ...(props.mode === 'agent' ? { interval: 'weekly' as const, start: daysAgo(90) } : {}),
});
const config = reactive<BacktestRequest>(defaults());
const result = shallowRef<BacktestResult | null>(null);
const estimate = ref<CallEstimate | null>(null);
/** 几千天的数据，只需要数组本身响应式 */
const dailyUpdates = shallowRef<DailyUpdate[]>(shallowReactive([]));
const statusText = ref('');
const error = ref('');
const sessionId = ref('');
const progress = ref({ current: 0, total: 0 });

let abortController: AbortController | null = null;

const strategy = computed(() => props.options?.strategies.find((s) => s.name === config.strategy));

const setDefaultParams = () => {
  config.params = Object.fromEntries((strategy.value?.params ?? []).map((p) => [p.name, p.default]));
};

const toggleAgent = (name: string) => {
  config.agents = config.agents.includes(name)
    ? config.agents.filter((n) => n !== name)
    : [...config.agents, name];
};

const resetConfig = () => {
  Object.assign(config, defaults());
  setDefaultParams();
};
// ── 自己新增的策略 ──
const own = computed(() => (strategy.value?.own ? (strategy.value as OwnStrategy) : undefined));
/** 打开的弹窗：'new' 是新增，否则是要修改的那一个 */
const editing = ref<OwnStrategy | 'new' | null>(null);
const removing = ref(false);
// ── 新建分析角色 ──
const addingRole = ref(false);
const newRole = ref('');
const roleNote = ref('');
function roleSaved(name: string) {
  void loadAgents().catch(() => {}); // 新角色的名称和头像
  addingRole.value = false;
  roleNote.value = '';
  newRole.value = name;
  emit('strategies');
}
let chosen = '';
watch(() => config.strategy, () => (removing.value = false));

function strategySaved(name: string) {
  editing.value = null;
  chosen = name;
  emit('strategies');
}
async function removeStrategy() {
  error.value = '';
  try {
    await call(`/strategies/${config.strategy}`, 'DELETE');
    chosen = DEFAULT_BACKTEST_CONFIG.strategy;
    emit('strategies');
  } catch (e) {
    error.value = friendlyError(e);
  }
  removing.value = false;
}
// 第一次取到选项时填默认值；之后只是策略列表变了，已经填好的内容不动
watch(
  () => props.options,
  (now, before) => {
    if (!now || !before) return resetConfig();
    if (newRole.value) {
      const usable = now.agents.some((a) => a.name === newRole.value);
      if (!usable) roleNote.value = tx('角色已保存，但它只用实时新闻或联网搜索，没有历史数据，不能参加回测。给它加上行情或财报工具就可以。');
      else if (!config.agents.includes(newRole.value)) toggleAgent(newRole.value);
      newRole.value = '';
    }
    if (!chosen) return;
    config.strategy = chosen;
    chosen = '';
    setDefaultParams();
  },
  { immediate: true },
);

// ── 展示 ──
const pct = (value: number | null | undefined, decimals = 2) =>
  value === null || value === undefined ? tx('无') : `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(decimals)}%`;
const ratio = (value: number | null | undefined) => pct(value === null || value === undefined ? null : value * 100);
/** 不带正号：波动、仓位、占比 */
const share = (value: number | null | undefined) => ratio(value).replace('+', '');
const num = (value: number | null | undefined) => (value === null || value === undefined ? tx('无') : value.toFixed(2));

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
  return [...segments, { key: 'all', label: tx('全区间'), metrics, benchmarks }].map((block) => ({
    key: block.key,
    label: block.label,
    period: tx('{0} 至 {1}', block.metrics.start ?? '', block.metrics.end ?? ''),
    columns: [
      { label: result.value!.mode === 'agent' ? 'Agent' : tx('策略'), metrics: block.metrics },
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

// ── 以前的回测：存在后端数据库里 ──
interface Stored { config: BacktestRequest; result: BacktestResult; days: DailyUpdate[] }
const past = ref<Saved[]>([]);
async function loadPast() {
  const all = await listSaved('backtest').catch(() => []);
  past.value = all.filter((r) => r.title.endsWith(` ${props.mode}`));
}
onMounted(loadPast);

async function openPast(id: string) {
  if (running.value) return;
  error.value = '';
  try {
    const item = (await getSaved<Stored>('backtest', id)).items[0]!;
    // null means "not given"; keep the form's own default there
    const given = Object.fromEntries(Object.entries(item.config).filter(([, v]) => v !== null));
    Object.assign(config, defaults(), given, { mode: props.mode });
    estimate.value = null;
    dailyUpdates.value = item.days;
    result.value = item.result;
  } catch (e) {
    error.value = friendlyError(e);
  }
}
async function removePast(id: string) {
  await removeSaved('backtest', id).catch((e) => (error.value = friendlyError(e)));
  await loadPast();
}

// ── 运行 ──
const CONNECT_S = 20;
const SILENCE_S = 60;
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
      void loadPast();
      return true;
    case 'cancelled':
      error.value = tx('回测已取消');
      return true;
    case 'error':
      error.value = data.error || tx('回测出错');
      return true;
    default:
      return false; // ping
  }
};

const readStream = async (body: ReadableStream<Uint8Array>) => {
  const reader = body.getReader();
  // 后端每 15 秒至少发一次心跳；这么久没有任何数据就是卡住了
  const read = () => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const silence = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(tx('后端超过 {0} 秒没有响应，已停止等待', SILENCE_S))), SILENCE_S * 1000);
    });
    return Promise.race([reader.read(), silence]).finally(() => clearTimeout(timer));
  };
  const decoder = new TextDecoder();
  let buffer = '';
  let event = '';
  let data = '';
  for (;;) {
    const { done, value } = await read();
    if (done) throw new Error(tx('连接中断，回测没有完成'));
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
  const mine = (abortController = new AbortController());
  let late = false;
  const connecting = setTimeout(() => {
    late = true;
    mine.abort();
  }, CONNECT_S * 1000);
  try {
    const response = await apiFetch(`${API_BASE}/api/v1/backtest-stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...config,
        end: config.end || undefined,
        oos_start: config.oos_start || undefined,
        split: props.mode === 'strategy' ? config.split : 'none',
        agents: config.agents.length ? config.agents : undefined,
        session_id: sessionId.value,
      }),
      signal: mine.signal,
    });
    clearTimeout(connecting);
    if (!response.ok || !response.body) throw httpError(response.status, (await response.json().catch(() => null))?.detail);
    await readStream(response.body);
  } catch (err: any) {
    if (late) error.value = tx('后端 {0} 秒内没有接受请求，可能正忙或已卡住。请稍后再试，或重启后端。', CONNECT_S);
    else error.value = err.name === 'AbortError' ? tx('回测已取消') : tx('回测失败：{0}', friendlyError(err));
    if (!late && err.name !== 'AbortError') void cancelBacktest(); // 不让它在后台继续花钱
  } finally {
    clearTimeout(connecting);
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
  <div class="pad">
    <form class="setup" @submit.prevent="runBacktest">
      <div class="form">
        <label>{{ tx('股票代码') }}<input v-model="config.symbol" class="field" type="text" placeholder="AAPL、0700.HK、600519" /></label>
        <label v-if="mode === 'strategy'">{{ tx('策略') }}
          <select v-model="config.strategy" class="field" data-test="strategy" @change="setDefaultParams">
            <option v-for="s in options?.strategies ?? []" :key="s.name" :value="s.name">{{ tr(s.label) }}</option>
            <option v-if="!options" :value="config.strategy">{{ config.strategy }}</option>
          </select>
        </label>
        <label>{{ tx('开始日期') }}<input v-model="config.start" class="field" type="date" /></label>
        <label>{{ tx('结束日期，留空到今天') }}<input v-model="config.end" class="field" type="date" /></label>
      </div>

      <div v-if="mode === 'strategy'" class="about">
        <ul v-if="own" class="small mute" data-test="own"><li v-for="l in own.lines[lang]" :key="l">{{ l }}</li></ul>
        <p v-else class="small mute">{{ tr(strategy?.description) || tx('固定规则，不调用模型，结果可复现') }}</p>
        <div class="flex small">
          <button type="button" class="btn slim" data-test="new-strategy" :disabled="running" @click="editing = 'new'">＋ {{ tx('新增策略') }}</button>
          <template v-if="own">
            <button type="button" class="quiet" :disabled="running" @click="editing = own">{{ tx('修改这个策略') }}</button>
            <button v-if="!removing" type="button" class="quiet" :disabled="running" @click="removing = true">{{ tx('删除') }}</button>
            <button v-else type="button" class="quiet" data-test="remove-strategy" @click="removeStrategy">{{ tx('确定删除') }}</button>
          </template>
        </div>
      </div>
      <template v-else>
        <div class="seg">
          <label v-for="a in options?.agents ?? []" :key="a.name" :title="a.description">
            <input type="checkbox" data-test="role" :checked="config.agents.includes(a.name)" @click="toggleAgent(a.name)" />{{ agentLabel(a.name) }}
          </label>
        </div>
        <div class="flex small"><button type="button" class="btn slim" data-test="new-role" :disabled="running" @click="addingRole = true">＋ {{ tx('新建角色') }}</button><span class="mute">{{ roleNote || tx('自己写分析方式，保存后就能参加回测') }}</span></div>
        <p class="small mute" data-test="contamination-hint">
          {{ tx('会调用模型并产生费用。') }}
          <template v-if="options?.model_cutoff">{{ tx('{0} 的知识截止到 {1}，更早的行情它可能见过，那一段成绩不能证明预测能力。', options.model, options.model_cutoff) }}</template>
          <template v-else>{{ tx('没有设置模型的知识截止日（BACKTEST_MODEL_CUTOFFS），整段结果都会标为“模型可能已见过”。') }}</template>
        </p>
      </template>

      <details class="fold" :open="more" @toggle="more = ($event.target as HTMLDetailsElement).open">
        <summary>{{ tx('更多设置：资金、费用、频率{0}', mode === 'strategy' ? tx('、策略参数、样本切分') : tx('、调用上限')) }}</summary>
        <div class="form more">
          <label>{{ tx('初始资金，按股票所在市场的货币') }}<input v-model.number="config.initial_cash" class="field" type="number" min="1" /></label>
          <label>{{ tx('决策频率') }}
            <select v-model="config.interval" class="field"><option value="daily">{{ tx('每个交易日') }}</option><option value="weekly">{{ tx('每周') }}</option><option value="monthly">{{ tx('每月') }}</option><option value="annually">{{ tx('每年') }}</option></select>
          </label>
          <template v-if="mode === 'strategy'">
            <label>{{ tx('样本切分') }}
              <select v-model="config.split" class="field" data-test="split"><option value="none">{{ tx('不切分') }}</option><option value="holdout">{{ tx('样本内 / 样本外') }}</option><option value="walk_forward">{{ tx('滚动窗口（自动选参）') }}</option></select>
            </label>
            <label v-if="config.split === 'holdout'">{{ tx('样本外起始日，留空取后 30%') }}<input v-model="config.oos_start" class="field" type="date" /></label>
            <label v-if="config.split === 'walk_forward'">{{ tx('滚动窗口段数') }}<input v-model.number="config.folds" class="field" type="number" min="2" max="10" /></label>
            <template v-else>
              <label v-for="p in strategy?.params ?? []" :key="p.name">{{ tx('{0}，{1} 到 {2}', tr(p.label), p.min, p.max) }}
                <input v-model.number="config.params[p.name]" class="field" type="number" data-test="param" :min="p.min" :max="p.max" :step="p.integer ? 1 : 'any'" />
              </label>
            </template>
          </template>
          <template v-else>
            <label>{{ tx('重复次数，看模型输出的波动') }}<input v-model.number="config.repeats" class="field" type="number" min="1" max="5" /></label>
            <label>{{ tx('模型调用上限') }}<input v-model.number="config.max_model_calls" class="field" type="number" min="1" :max="options?.max_model_calls_limit" /></label>
            <label><span>{{ tx('最小置信度') }} <span class="num">{{ config.min_confidence.toFixed(1) }}</span></span><input v-model.number="config.min_confidence" type="range" min="0" max="1" step="0.1" /></label>
            <label class="tick"><input v-model="config.anonymize" type="checkbox" />{{ tx('对模型隐藏代码、日期和价格水平') }}</label>
          </template>
          <label><span>{{ tx('手续费率') }} <span class="num">{{ (config.commission * 100).toFixed(2) }}%</span></span><input v-model.number="config.commission" type="range" min="0" max="0.005" step="0.0001" /></label>
          <label><span>{{ tx('滑点') }} <span class="num">{{ (config.slippage * 100).toFixed(2) }}%</span></span><input v-model.number="config.slippage" type="range" min="0" max="0.002" step="0.0001" /></label>
          <label><span>{{ tx('仓位上限') }} <span class="num">{{ (config.position_cap * 100).toFixed(0) }}%</span></span><input v-model.number="config.position_cap" type="range" min="0" max="1" step="0.05" /></label>
          <label><span>{{ tx('再平衡阈值') }} <span class="num">{{ (config.rebalance_threshold * 100).toFixed(1) }}%</span></span><input v-model.number="config.rebalance_threshold" type="range" min="0" max="0.1" step="0.01" /></label>
        </div>
      </details>

      <div class="flex">
        <button type="submit" class="btn main" :disabled="running || !config.symbol.trim() || !config.start" data-test="run">{{ running ? tx('回测中') : tx('运行回测') }}</button>
        <button v-if="running" type="button" class="btn" @click="cancelBacktest">{{ tx('取消') }}</button>
        <button v-else type="button" class="quiet small push" @click="resetConfig">{{ tx('恢复默认设置') }}</button>
        <span v-if="running" class="flex mute" role="status"><i class="dot run" />{{ tr(statusText) || (progress.total ? tx('{0} / {1} 个交易日', progress.current, progress.total) : tx('正在取行情')) }}<template v-if="lastValue">{{ tx('，资金 {0}', lastValue.toFixed(0)) }}</template></span>
      </div>
      <span v-if="running" class="track" aria-hidden="true"><i v-for="n in 40" :key="n" class="dot" :class="progress.total && n <= (progress.current / progress.total) * 40 ? 'on' : 'off'" /></span>
      <p v-if="estimate" class="small mute" data-test="estimate">
        {{ tx('{0} 个决策日 × {1} 个角色 × {2} 次，预计约 {3} 次模型调用，上限 {4}，已缓存 {5} 个决策', estimate.decision_dates, estimate.roles, estimate.repeats, estimate.estimated_calls, estimate.limit, estimate.cached_decisions) }}
      </p>
      <p v-if="error" class="fault error-message" role="alert">{{ tr(error) }}</p>
    </form>

    <NewRole v-if="addingRole" @saved="roleSaved" @close="addingRole = false" />
    <StrategyDialog v-if="editing" :strategy="editing === 'new' ? undefined : editing" @saved="strategySaved" @close="editing = null" />

    <details v-if="past.length" class="fold past">
      <summary>{{ tx('以前的回测，{0} 次', past.length) }}</summary>
      <p v-for="r in past" :key="r.id" class="flex">
        <button type="button" class="open" :disabled="running" @click="openPast(r.id)">{{ r.title.replace(/ \w+$/, '') }} <span class="small mute">{{ localTime(r.created_at) }}</span></button>
        <button type="button" class="quiet small push" @click="removePast(r.id)">{{ tx('删除') }}</button>
      </p>
    </details>

    <section v-if="result" class="head">
      <p class="mute">{{ tx('{0}，{1} 至 {2}', result.symbol, result.period.start, result.period.end) }}</p>
      <h1><span class="move big" :class="trend(result.total_return_pct)">{{ pct(result.total_return_pct) }}</span></h1>
      <p>{{ tx('{0} 变成 {1} {2}，成交 {3} 次，最大回撤 {4}', result.start_value.toFixed(0), result.end_value.toFixed(0), result.currency, result.total_trades, pct(result.max_drawdown_pct)) }}</p>
      <p v-for="n in result.notices" :key="n.text" class="notice small" :class="[n.level, n.level === 'info' ? 'mute' : 'fault']">{{ tr(n.text) }}</p>
    </section>

    <section v-if="bars.length > 1">
      <h3>{{ tx('净值{0}', result ? '' : tx('（只有已跑完的部分）')) }}</h3>
      <EquityDots :days="dailyUpdates" :start-value="startValue" :agent="isAgent" />
    </section>
    <section v-if="bars.length > 1">
      <h3>{{ tx('价格与成交') }}</h3>
      <BacktestCandleChart :bars="bars" :trades="shownTrades" />
    </section>

    <template v-if="result">
      <section v-for="t in tables" :key="t.key" :class="t.key" data-test="segment">
        <h3>{{ tr(t.label) }}<span class="small mute">{{ t.period }}</span></h3>
        <div class="scroll-x"><table class="grid-table">
          <thead><tr><th /><th v-for="c in t.columns" :key="c.label" class="r">{{ tr(c.label) }}</th></tr></thead>
          <tbody><tr v-for="row in METRIC_ROWS" :key="row.label"><th>{{ tx(row.label) }}</th><td v-for="c in t.columns" :key="c.label" class="r num">{{ row.show(c.metrics) }}</td></tr></tbody>
        </table></div>
      </section>

      <section v-if="result.walk_forward">
        <h3>{{ tx('滚动窗口') }}<span class="small mute">{{ tx('每段从 {0} 组参数里选训练期夏普最高的', result.walk_forward.trials) }}</span></h3>
        <div class="scroll-x"><table class="grid-table">
          <thead><tr><th>{{ tx('测试区间') }}</th><th>{{ tx('选中参数') }}</th><th class="r">{{ tx('训练夏普') }}</th><th class="r">{{ tx('测试夏普') }}</th><th class="r">{{ tx('测试收益') }}</th></tr></thead>
          <tbody><tr v-for="f in result.walk_forward.folds" :key="f.test.start">
            <th>{{ tx('{0} 至 {1}', f.test.start, f.test.end) }}</th><td>{{ Object.entries(f.params).map(([k, v]) => `${k}=${v}`).join(', ') }}</td>
            <td class="r num">{{ num(f.train_sharpe) }}</td><td class="r num">{{ num(f.test_sharpe) }}</td><td class="r num">{{ ratio(f.test_return) }}</td>
          </tr></tbody>
        </table></div>
      </section>

      <p v-if="result.agent" class="small mute">
        {{ tx('调用模型 {0} 次，命中缓存 {1} 次。', result.agent.model_calls, result.agent.cache_hits) }}<template v-if="result.variance">{{ tx('重复 {0} 次：平均收益 {1}，标准差 {2}，投票一致率 {3}。', result.variance.runs, ratio(result.variance.mean), share(result.variance.stdev), share(result.variance.vote_agreement)) }}</template>
      </p>
      <p v-if="result.last_signal" class="last">{{ tx('最后一次信号：{0}，目标仓位 {1}%', voteLabel(result.last_signal.vote), (result.last_signal.target_position_pct * 100).toFixed(0)) }}<template v-if="isAgent">{{ tx('，置信度 {0}%', (result.last_signal.confidence * 100).toFixed(0)) }}</template></p>

      <details v-if="result.trades.length" class="fold">
        <summary>{{ tx('成交记录，{0} 笔', result.trades.length) }}</summary>
        <div class="scroll-x deals"><table class="grid-table">
          <thead><tr><th>{{ tx('日期') }}</th><th>{{ tx('方向') }}</th><th class="r">{{ tx('股数') }}</th><th class="r">{{ tx('价格') }}</th><th class="r">{{ tx('费用') }}</th></tr></thead>
          <tbody><tr v-for="(t, i) in result.trades" :key="i" :title="tr(t.reason)"><td>{{ t.date }}</td><td>{{ t.side === 'buy' ? tx('买入') : tx('卖出') }}</td><td class="r num">{{ t.shares }}</td><td class="r num">{{ t.price.toFixed(2) }}</td><td class="r num">{{ t.cost.toFixed(2) }}</td></tr></tbody>
        </table></div>
      </details>
    </template>
  </div>
</template>

<style scoped>
.move.big { padding: 4px 16px; border-radius: 8px; font-size: inherit; line-height: 1.2; }
.pad { padding-top: 16px; }
.setup { display: flex; flex-direction: column; gap: 16px; }
.about { display: flex; flex-direction: column; gap: 10px; }
.about ul { list-style: none; padding: 0; margin: 0; }
.about .flex { gap: 18px; }
.past { margin-top: 20px; max-height: 260px; overflow: auto; }
.past p { padding: 6px 0; }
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

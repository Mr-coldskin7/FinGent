<script setup lang="ts">
/**
 * 银行反洗钱（AML）可疑交易监测与人工合规复核演示面板。
 * 数据全部来自 /api/v1/aml/* 模拟香港银行交易流水，不含真实客户信息。
 */
import { computed, onMounted, ref, watch } from 'vue';
import { API_BASE, apiFetch } from '../utils/api';
import { friendlyError, httpError } from '../utils/errors';
import { tx } from '../utils/i18n';

type RuleCode = 'structuring' | 'rapid_pass_through' | 'late_night_large';
type ReviewStatus = 'pending' | 'confirmed_suspicious' | 'escalated' | 'dismissed';
type ReviewAction = 'confirmed_suspicious' | 'escalated' | 'dismissed';

interface BankTransaction {
  tx_id: string;
  account_id: string;
  account_name: string;
  counterparty: string;
  direction: 'in' | 'out';
  amount_usd: number;
  currency: string;
  timestamp: string;
  channel: 'FPS' | 'SWIFT' | 'WIRE' | 'CHATS';
  memo: string;
  is_simulated: boolean;
}

interface ConfirmItem {
  id: string;
  reason_type?: string;
  text: string;
  checked?: boolean;
}

interface ReviewRecord {
  case_id?: string;
  action: ReviewAction;
  checked_item_ids: string[];
  operator: string;
  note: string;
  reviewed_at: string;
}

interface SuspiciousCase {
  case_id: string;
  rule_code: RuleCode;
  rule_label: string;
  risk_level: 'HIGH' | 'MEDIUM';
  account_id: string;
  account_name: string;
  title: string;
  summary: string;
  total_amount_usd: number;
  detected_at: string;
  occurred_at: string;
  matched_tx_ids: string[];
  matched_transactions: BankTransaction[];
  requires_human_review: boolean;
  human_confirm_items: ConfirmItem[];
  action_recommendations: string[];
  is_simulated: boolean;
  review_status: ReviewStatus;
  review_record: ReviewRecord | null;
}

interface RuleDefinition {
  rule_code: RuleCode;
  rule_label: string;
  description: string;
  thresholds: Record<string, number>;
}

interface AmlSummary {
  total_transactions: number;
  total_accounts: number;
  total_cases: number;
  high_risk_cases: number;
  medium_risk_cases: number;
  pending_review_cases: number;
  reviewed_cases: number;
  by_rule: Record<RuleCode, number>;
  by_status: Record<ReviewStatus, number>;
}

interface AmlDemoResponse {
  success: boolean;
  is_simulated: boolean;
  disclaimer: string;
  rules: RuleDefinition[];
  summary: AmlSummary;
  transactions: BankTransaction[];
  cases: SuspiciousCase[];
  events: Record<string, unknown>[];
}

const DEFAULT_DISCLAIMER =
  '模拟数据 · 本页面使用合成银行流水演示反洗钱（AML）可疑交易监测与人工合规审查流程，不含真实客户数据。';

const STATUS_LABEL: Record<ReviewStatus, string> = {
  pending: '待人工复核',
  confirmed_suspicious: '已确认可疑',
  escalated: '已升级合规上报',
  dismissed: '已标记误报',
};

const emit = defineEmits<{ consult: [event: Record<string, unknown>, title: string] }>();

const loading = ref(false);
const error = ref('');
const disclaimer = ref(DEFAULT_DISCLAIMER);
const rules = ref<RuleDefinition[]>([]);
const transactions = ref<BankTransaction[]>([]);
const cases = ref<SuspiciousCase[]>([]);
const events = ref<Record<string, unknown>[]>([]);
const filter = ref<'all' | RuleCode>('all');
const selectedCaseId = ref('');

const checkedIds = ref<string[]>([]);
const operator = ref('合规复核员');
const note = ref('');
const submitting = ref(false);
const reviewError = ref('');
const reviewNotice = ref('');

const filteredCases = computed(() =>
  filter.value === 'all' ? cases.value : cases.value.filter((c) => c.rule_code === filter.value),
);

const activeCase = computed<SuspiciousCase | null>(
  () => filteredCases.value.find((c) => c.case_id === selectedCaseId.value) ?? filteredCases.value[0] ?? null,
);

const pendingCount = computed(() => cases.value.filter((c) => c.review_status === 'pending').length);

const ruleCounts = computed<Record<RuleCode, number>>(() => ({
  structuring: cases.value.filter((c) => c.rule_code === 'structuring').length,
  rapid_pass_through: cases.value.filter((c) => c.rule_code === 'rapid_pass_through').length,
  late_night_large: cases.value.filter((c) => c.rule_code === 'late_night_large').length,
}));

const filterTabs = computed(() => [
  { id: 'all' as const, label: tx('全部'), count: cases.value.length },
  { id: 'structuring' as const, label: tx('拆分转账'), count: ruleCounts.value.structuring },
  { id: 'rapid_pass_through' as const, label: tx('快进快出'), count: ruleCounts.value.rapid_pass_through },
  { id: 'late_night_large' as const, label: tx('深夜大额'), count: ruleCounts.value.late_night_large },
]);

const flaggedTxIds = computed(() => {
  const set = new Set<string>();
  for (const c of cases.value) {
    for (const id of c.matched_tx_ids) set.add(id);
  }
  return set;
});

function syncReviewForm(item: SuspiciousCase | null) {
  reviewError.value = '';
  reviewNotice.value = '';
  if (!item) {
    checkedIds.value = [];
    note.value = '';
    return;
  }
  if (item.review_record) {
    checkedIds.value = [...item.review_record.checked_item_ids];
    operator.value = item.review_record.operator || '合规复核员';
    note.value = item.review_record.note || '';
  } else {
    checkedIds.value = item.human_confirm_items.filter((i) => i.checked).map((i) => i.id);
    note.value = '';
  }
}

watch(
  filteredCases,
  (list) => {
    if (!list.length) {
      selectedCaseId.value = '';
      return;
    }
    if (!list.some((c) => c.case_id === selectedCaseId.value)) {
      selectedCaseId.value = list[0]!.case_id;
    }
  },
  { immediate: true },
);

watch(activeCase, (item) => syncReviewForm(item), { immediate: true });

function usd(amount: number): string {
  return `$${amount.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function shortTime(iso: string): string {
  return iso ? iso.slice(0, 16).replace('T', ' ') : '-';
}

function eventForCase(item: SuspiciousCase): Record<string, unknown> {
  const found = events.value.find((ev) => {
    const raw = ev.raw_data as Record<string, unknown> | undefined;
    return raw?.case_id === item.case_id;
  });
  if (found) return found;
  const dayCompact = item.occurred_at.slice(0, 10).replace(/-/g, '');
  return {
    event_id: `evt_${dayCompact}_${item.account_id}_${item.rule_code}`,
    event_type: 'suspicious_transaction',
    symbol: null,
    related_symbols: [],
    occurred_at: item.occurred_at,
    detected_at: item.detected_at,
    title: item.title,
    summary: item.summary,
    source_name: '银行反洗钱规则引擎（模拟数据）',
    source_url: '',
    raw_data: {
      is_simulated: true,
      region: 'HK',
      case_id: item.case_id,
      rule_code: item.rule_code,
      rule_label: item.rule_label,
      account_id: item.account_id,
      total_amount_usd: item.total_amount_usd,
      matched_tx_ids: item.matched_tx_ids,
      requires_human_review: true,
      human_confirm_items: item.human_confirm_items,
      triggers: [`aml_${item.rule_code}`],
    },
  };
}

function consultCase(item: SuspiciousCase) {
  emit('consult', eventForCase(item), item.title);
}

async function loadDemo() {
  loading.value = true;
  error.value = '';
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/aml/demo`);
    const body = (await res.json().catch(() => null)) as (AmlDemoResponse & { detail?: unknown }) | null;
    if (!res.ok || !body?.success) {
      throw httpError(res.status, body?.detail);
    }
    disclaimer.value = DEFAULT_DISCLAIMER;
    rules.value = body.rules ?? [];
    transactions.value = body.transactions ?? [];
    cases.value = body.cases ?? [];
    events.value = body.events ?? [];
    if (cases.value.length && !cases.value.some((c) => c.case_id === selectedCaseId.value)) {
      selectedCaseId.value = cases.value[0]!.case_id;
    }
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    loading.value = false;
  }
}

async function submitReview(action: ReviewAction) {
  const target = activeCase.value;
  if (!target || submitting.value) return;
  submitting.value = true;
  reviewError.value = '';
  reviewNotice.value = '';
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/aml/cases/${encodeURIComponent(target.case_id)}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action,
        checked_item_ids: checkedIds.value,
        operator: operator.value.trim() || '合规复核员',
        note: note.value.trim(),
      }),
    });
    const body = (await res.json().catch(() => null)) as {
      success?: boolean;
      case?: SuspiciousCase;
      event?: Record<string, unknown>;
      detail?: unknown;
    } | null;
    if (!res.ok || !body?.success || !body.case) {
      throw httpError(res.status, body?.detail);
    }
    const updated = body.case;
    cases.value = cases.value.map((c) => (c.case_id === updated.case_id ? updated : c));
    if (body.event) {
      events.value = events.value.map((ev) => {
        const raw = ev.raw_data as Record<string, unknown> | undefined;
        return raw?.case_id === updated.case_id ? body.event! : ev;
      });
    }
    syncReviewForm(updated);
    reviewNotice.value = tx('已保存人工复核结论：{0}', tx(STATUS_LABEL[updated.review_status]));
  } catch (e) {
    reviewError.value = friendlyError(e);
  } finally {
    submitting.value = false;
  }
}

onMounted(loadDemo);
</script>

<template>
  <div class="view">
    <div class="pad">
      <div class="disclaimer" role="note" data-testid="aml-disclaimer">
        <span class="sim-badge">{{ tx('模拟数据') }}</span>
        <p>{{ disclaimer }}</p>
      </div>

      <p v-if="error" class="fault" role="alert">{{ error }}</p>

      <section class="summary-strip" :aria-label="tx('监测规则概览')">
        <div v-for="r in rules" :key="r.rule_code" class="stat-box">
          <div class="flex stat-head">
            <span class="small mute">{{ tx(r.rule_label) }}</span>
            <span class="num push">{{ ruleCounts[r.rule_code] }}</span>
          </div>
          <p class="small mute desc">{{ r.description }}</p>
        </div>
        <div class="stat-box pending-box">
          <div class="flex stat-head">
            <span class="small mute">{{ tx('待人工复核') }}</span>
            <span class="num push" data-testid="pending-count">{{ pendingCount }}</span>
          </div>
          <p class="small mute desc">
            {{ tx('共监测 {0} 笔模拟流水，命中 {1} 件案例；所有可疑案例均需人工合规复核后处置。', transactions.length, cases.length) }}
          </p>
        </div>
      </section>

      <div class="flex toolbar">
        <div class="tabs" role="tablist" :aria-label="tx('按规则筛选')">
          <button
            v-for="tab in filterTabs"
            :key="tab.id"
            type="button"
            role="tab"
            :aria-selected="filter === tab.id"
            @click="filter = tab.id"
          >
            <i class="dot" />{{ tab.label }} {{ tab.count }}
          </button>
        </div>
        <button type="button" class="btn slim push" :disabled="loading" @click="loadDemo">
          {{ loading ? tx('加载中') : tx('刷新') }}
        </button>
      </div>

      <p v-if="loading && !cases.length" class="flex mute gap" role="status">
        <i class="dot run" />{{ tx('正在扫描模拟银行流水') }}
      </p>
      <p v-else-if="!filteredCases.length && !error" class="mute gap">
        {{ tx('当前规则筛选下没有命中的可疑交易案例。') }}
      </p>

      <section v-else class="case-list" :aria-label="tx('可疑交易案例列表')">
        <button
          v-for="c in filteredCases"
          :key="c.case_id"
          type="button"
          class="case-card"
          :class="{ active: activeCase?.case_id === c.case_id }"
          data-testid="aml-case-card"
          @click="selectedCaseId = c.case_id"
        >
          <div class="flex card-top">
            <span class="sim-badge">{{ tx('模拟数据') }}</span>
            <span class="small tag">{{ tx(c.rule_label) }}</span>
            <span class="small flex risk-tag">
              <i class="dot" :class="c.risk_level === 'HIGH' ? 'on' : ''" />
              {{ c.risk_level === 'HIGH' ? tx('高风险') : tx('中风险') }}
            </span>
            <span class="small mute push status-tag">{{ tx(STATUS_LABEL[c.review_status]) }}</span>
          </div>
          <h3>{{ c.title }}</h3>
          <p class="small mute">
            {{ c.account_name }}（{{ c.account_id }}）· {{ shortTime(c.occurred_at) }} ·
            {{ tx('涉及 {0} 笔交易', c.matched_tx_ids.length) }} ·
            <strong class="amt">{{ usd(c.total_amount_usd) }}</strong>
          </p>
        </button>
      </section>

      <article v-if="activeCase" class="detail" data-testid="aml-case-detail">
        <div class="flex detail-head">
          <div class="flex">
            <span class="sim-badge">{{ tx('模拟数据') }}</span>
            <span class="small tag">{{ tx(activeCase.rule_label) }}</span>
            <span class="small flex">
              <i class="dot" :class="activeCase.risk_level === 'HIGH' ? 'on' : ''" />
              {{ activeCase.risk_level === 'HIGH' ? tx('高风险') : tx('中风险') }}
            </span>
            <span class="small mute" data-testid="detail-status">{{ tx(STATUS_LABEL[activeCase.review_status]) }}</span>
          </div>
          <button
            type="button"
            class="btn slim push"
            @click="consultCase(activeCase)"
          >
            {{ tx('转风险指挥中心会诊') }}
          </button>
        </div>

        <h2>{{ activeCase.title }}</h2>
        <p class="summary">{{ activeCase.summary }}</p>
        <p class="small mute meta-line">
          {{ tx('案例编号') }}：{{ activeCase.case_id }} ·
          {{ tx('账户') }}：{{ activeCase.account_name }}（{{ activeCase.account_id }}） ·
          {{ tx('涉案金额') }}：<span class="num">{{ usd(activeCase.total_amount_usd) }}</span>
        </p>

        <section class="sub-sec">
          <h3>{{ tx('命中交易明细') }}</h3>
          <div class="scroll-x">
            <table class="grid-table small">
              <thead>
                <tr>
                  <th>{{ tx('交易号') }}</th>
                  <th>{{ tx('时间（+08:00）') }}</th>
                  <th>{{ tx('方向') }}</th>
                  <th class="r">{{ tx('金额 (USD)') }}</th>
                  <th>{{ tx('通道') }}</th>
                  <th>{{ tx('对手方') }}</th>
                  <th>{{ tx('摘要') }}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="t in activeCase.matched_transactions" :key="t.tx_id">
                  <td>{{ t.tx_id }}</td>
                  <td>{{ shortTime(t.timestamp) }}</td>
                  <td>{{ t.direction === 'in' ? tx('转入') : tx('转出') }}</td>
                  <td class="r num">{{ usd(t.amount_usd) }}</td>
                  <td>{{ t.channel }}</td>
                  <td>{{ t.counterparty }}</td>
                  <td class="mute">{{ t.memo }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section v-if="activeCase.action_recommendations.length" class="sub-sec">
          <h3>{{ tx('合规处置建议') }}</h3>
          <ul class="recs">
            <li v-for="rec in activeCase.action_recommendations" :key="rec">{{ rec }}</li>
          </ul>
        </section>

        <section class="sub-sec review" data-testid="aml-review-section">
          <h3>{{ tx('人工合规复核清单') }}</h3>
          <p class="small mute">{{ tx('请逐项核验后选择合规处置结论，系统将持久化留痕（不自动冻结账户）。') }}</p>

          <label v-for="item in activeCase.human_confirm_items" :key="item.id" class="tick">
            <input v-model="checkedIds" type="checkbox" :value="item.id" />
            <span>{{ item.text }}</span>
          </label>

          <div class="review-inputs">
            <input
              v-model="operator"
              class="field op-input"
              maxlength="40"
              :placeholder="tx('复核人')"
              :aria-label="tx('复核人')"
            />
            <input
              v-model="note"
              class="field note-input"
              maxlength="500"
              :placeholder="tx('合规复核备注（可选）')"
              :aria-label="tx('合规复核备注')"
            />
          </div>

          <p v-if="reviewError" class="fault" role="alert">{{ reviewError }}</p>
          <p v-if="reviewNotice" class="small notice" role="status">{{ reviewNotice }}</p>

          <div class="flex review-actions">
            <button
              type="button"
              class="btn main"
              :disabled="submitting"
              @click="submitReview('confirmed_suspicious')"
            >
              {{ tx('确认可疑') }}
            </button>
            <button
              type="button"
              class="btn"
              :disabled="submitting"
              @click="submitReview('escalated')"
            >
              {{ tx('升级合规上报') }}
            </button>
            <button
              type="button"
              class="btn"
              :disabled="submitting"
              @click="submitReview('dismissed')"
            >
              {{ tx('标记误报') }}
            </button>
          </div>

          <p v-if="activeCase.review_record" class="small mute audit-line" data-testid="review-record">
            {{ tx('最近复核留痕') }}：{{ tx(STATUS_LABEL[activeCase.review_status]) }} ·
            {{ activeCase.review_record.operator }} ·
            {{ shortTime(activeCase.review_record.reviewed_at) }}
            <template v-if="activeCase.review_record.note"> · {{ activeCase.review_record.note }}</template>
          </p>
        </section>
      </article>

      <section v-if="transactions.length" class="ledger-sec">
        <details class="fold">
          <summary>{{ tx('展开完整模拟银行流水（共 {0} 笔，含正常对照组）', transactions.length) }}</summary>
          <div class="scroll-x ledger-wrap">
            <table class="grid-table small">
              <thead>
                <tr>
                  <th>{{ tx('交易号') }}</th>
                  <th>{{ tx('时间（+08:00）') }}</th>
                  <th>{{ tx('账户') }}</th>
                  <th>{{ tx('方向') }}</th>
                  <th class="r">{{ tx('金额 (USD)') }}</th>
                  <th>{{ tx('通道') }}</th>
                  <th>{{ tx('对手方') }}</th>
                  <th>{{ tx('监测状态') }}</th>
                  <th>{{ tx('摘要') }}</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="t in transactions" :key="t.tx_id" :class="{ flagged: flaggedTxIds.has(t.tx_id) }">
                  <td>{{ t.tx_id }}</td>
                  <td>{{ shortTime(t.timestamp) }}</td>
                  <td>{{ t.account_id }}</td>
                  <td>{{ t.direction === 'in' ? tx('转入') : tx('转出') }}</td>
                  <td class="r num">{{ usd(t.amount_usd) }}</td>
                  <td>{{ t.channel }}</td>
                  <td>{{ t.counterparty }}</td>
                  <td>
                    <span class="flex flag-cell">
                      <i class="dot" :class="flaggedTxIds.has(t.tx_id) ? 'on' : 'off'" />
                      {{ flaggedTxIds.has(t.tx_id) ? tx('命中规则') : tx('正常基线') }}
                    </span>
                  </td>
                  <td class="mute">{{ t.memo }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </details>
      </section>
    </div>
  </div>
</template>

<style scoped>
.disclaimer {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 12px 16px;
  border: 1px solid var(--fg);
  background: var(--soft);
  margin-bottom: 22px;
}
.disclaimer p {
  font-size: 13px;
  line-height: 1.55;
}
.sim-badge {
  flex: none;
  display: inline-block;
  padding: 1px 8px;
  border: 1px solid var(--fg);
  border-radius: 999px;
  font-size: 12px;
  line-height: 1.6;
  font-weight: 600;
  white-space: nowrap;
}
.tag {
  padding: 1px 8px;
  border: 1px solid var(--line);
  border-radius: 999px;
  white-space: nowrap;
}
.summary-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 24px;
}
.stat-box {
  border: 1px solid var(--line);
  padding: 12px 14px;
  background: var(--bg);
}
.pending-box {
  background: var(--soft);
}
.stat-head {
  margin-bottom: 6px;
}
.desc {
  line-height: 1.5;
}
.toolbar {
  border-bottom: 1px solid var(--line);
  padding-bottom: 6px;
}
.gap {
  margin-top: 18px;
}
.case-list {
  display: grid;
  gap: 10px;
  margin-top: 18px;
}
.case-card {
  width: 100%;
  border: 1px solid var(--line);
  padding: 14px 16px;
  background: var(--bg);
  transition: border-color 0.15s ease;
}
.case-card:hover,
.case-card.active {
  border-color: var(--fg);
}
.case-card.active {
  background: var(--soft);
}
.card-top {
  margin-bottom: 8px;
}
.case-card h3 {
  margin-bottom: 6px;
  overflow-wrap: anywhere;
}
.risk-tag {
  gap: 6px;
}
.amt {
  color: var(--fg);
  font-weight: 600;
}
.detail {
  margin-top: 26px;
  border-top: 1px solid var(--fg);
  padding-top: 20px;
}
.detail-head {
  margin-bottom: 12px;
}
.detail h2 {
  margin-bottom: 10px;
}
.summary {
  margin-bottom: 8px;
}
.meta-line {
  margin-bottom: 16px;
}
.sub-sec {
  margin-top: 26px;
}
.sub-sec h3 {
  margin-bottom: 10px;
}
.recs {
  padding-left: 18px;
}
.recs li + li {
  margin-top: 6px;
}
.review-inputs {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin: 12px 0 14px;
}
.op-input {
  width: 180px;
}
.note-input {
  flex: 1;
  min-width: 240px;
}
.review-actions {
  margin-top: 12px;
}
.notice {
  margin: 8px 0;
  border-left: 3px solid var(--fg);
  padding: 4px 10px;
}
.audit-line {
  margin-top: 12px;
}
.ledger-sec {
  margin-top: 34px;
}
.ledger-wrap {
  padding-top: 12px;
}
.flagged {
  background: var(--soft);
}
.flag-cell {
  gap: 6px;
  white-space: nowrap;
}
@media (max-width: 860px) {
  .summary-strip {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
@media (max-width: 560px) {
  .summary-strip {
    grid-template-columns: 1fr;
  }
}
</style>

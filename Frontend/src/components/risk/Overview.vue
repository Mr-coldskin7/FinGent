<script setup lang="ts">
/** 风险总览：所有来源的预警在同一个列表，点开看六个环节的实际状态。数据只从 source 来。 */
import { computed, onActivated, onDeactivated, onMounted, reactive, ref, watch } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tx } from '../../utils/i18n';
import {
  LEVELS, STATUS, isCase, liveAlerts, opened, type AlertDetail, type AlertList as Found, type AlertSource, type Decision,
} from '../../utils/risk';
import AlertFlow from './AlertFlow.vue';
import AlertList from './AlertList.vue';
import AlertReport from './AlertReport.vue';

const props = withDefaults(defineProps<{ source?: AlertSource }>(), { source: () => liveAlerts });

const filter = reactive({ category: '', risk_level: '', status: '' });
const found = ref<Found | null>(null);
const detail = ref<AlertDetail | null>(null);
const loading = ref(false);
const error = ref('');
/** 只有最后一次请求的结果算数 */
let turn = 0;

async function fetching<T>(work: Promise<T>, done: (body: T) => void) {
  const mine = ++turn;
  loading.value = true;
  error.value = '';
  try {
    const body = await work;
    if (mine === turn) done(body);
  } catch (e) {
    if (mine === turn) error.value = friendlyError(e);
  } finally {
    if (mine === turn) loading.value = false;
  }
}
const load = () => fetching(props.source.list({ ...filter }), (body) => (found.value = body));
const open = (id: string) => fetching(props.source.detail(id), (body) => (detail.value = body));
function back() {
  detail.value = null;
  void load();
}
const decide = computed(() => {
  const save = props.source.decide;
  if (!save) return undefined;
  return async (d: Decision) => {
    const id = detail.value!.alert.alert_id;
    await save(id, d);
    await open(id);
  };
});
const canConsult = computed(() => !!props.source.consult && detail.value?.alert.status === 'pending' && !!detail.value.event);

function start() {
  const id = opened.value ?? detail.value?.alert.alert_id;
  opened.value = null;
  if (id) void open(id);
  else void load();
}
watch(filter, load);
// Hidden by KeepAlive the watcher still runs; then the request is left for onActivated.
let active = false;
watch(opened, (id) => id && active && start());
onMounted(() => {
  active = true;
  start();
});
// Decisions and consultations made on another tab must show when this one comes back.
onActivated(() => {
  if (!active) start();
  active = true;
});
onDeactivated(() => (active = false));
</script>

<template>
  <div class="view">
    <div class="pad">
      <template v-if="detail">
        <div class="flex">
          <button type="button" class="quiet" @click="back">{{ tx('返回') }}</button>
          <span class="mute small">{{ tx(detail.alert.category_label ?? '其他') }}</span>
          <button v-if="canConsult" type="button" class="btn slim push" @click="source.consult!(detail.alert)">{{ detail.alert.consulted ? tx('重新会诊') : tx('发起会诊') }}</button>
        </div>
        <p v-if="error" class="fault" role="alert">{{ error }}</p>
        <AlertFlow :steps="detail.flow" />
        <p v-if="canConsult && !detail.alert.private && !isCase(detail.alert)" class="small mute">{{ tx('这条预警所有账号共用，会诊按样例组合计算，不使用你的持仓。') }}</p>
        <AlertReport :key="detail.alert.alert_id + detail.alert.status" :alert="detail.alert" with-steps :decide="decide" />
      </template>
      <template v-else>
        <div class="flex">
          <h2>{{ tx('风险总览') }}</h2>
          <button type="button" class="btn slim push" :disabled="loading" @click="load">{{ tx('刷新') }}</button>
        </div>
        <p class="mute">{{ tx('发现 → 关联对象 → 分级 → 会诊 → 人工确认 → 推送。所有来源的预警都在这里，最紧急的在前。') }}</p>
        <div class="flex filters">
          <select v-model="filter.category" class="field" :aria-label="tx('来源')">
            <option value="">{{ tx('全部来源') }}</option>
            <option v-for="c in found?.categories ?? []" :key="c.id" :value="c.id">{{ tx(c.label) }} {{ c.count }}</option>
          </select>
          <select v-model="filter.risk_level" class="field" :aria-label="tx('等级')">
            <option value="">{{ tx('全部等级') }}</option>
            <option v-for="(name, id) in LEVELS" :key="id" :value="id">{{ tx(name) }}</option>
          </select>
          <select v-model="filter.status" class="field" :aria-label="tx('状态')">
            <option value="">{{ tx('全部状态') }}</option>
            <option v-for="(name, id) in STATUS" :key="id" :value="id">{{ tx(name) }}</option>
          </select>
          <span v-if="found" class="small mute" role="status">{{ tx('待确认 {0} 条，另有模拟案例 {1} 条', found.counts.pending, found.counts.simulated) }}</span>
        </div>
        <p v-if="error" class="fault" role="alert">{{ error }}</p>
        <p v-if="loading && !found" class="flex mute" role="status"><i class="dot run" />{{ tx('加载中') }}</p>
        <p v-else-if="found && !found.alerts.length" class="mute">{{ tx('没有符合条件的预警。') }}</p>
        <AlertList v-if="found" :alerts="found.alerts" @open="open" />
        <p v-if="found && found.alerts.length >= 200" class="small mute more">{{ tx('只显示最紧急的 200 条，请用筛选缩小范围。') }}</p>
      </template>
    </div>
  </div>
</template>

<style scoped>
.filters { margin: 18px 0 8px; }
.filters select { flex: 0 1 170px; }
.more { margin-top: 14px; }
</style>

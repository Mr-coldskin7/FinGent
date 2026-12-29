<script setup lang="ts">
import { tx } from '../utils/i18n';
import { API_BASE, apiFetch } from '../utils/api';
/**
 * 规则管理：列出当前用户的纠正规则，可启用/禁用/删除。
 * 规则来自分析结果下的「纠正规则」反馈；启用的规则会注入对应 Agent 的提示词，禁用后不再注入。
 * 数据来自 /api/v1/memory/rules*。
 */
import { ref, computed, watch, onMounted } from 'vue';
import { friendlyError } from '../utils/errors';
import type { MemoryRule } from '../types';
import { agentLabel as agentShortLabel } from '../utils/agents';

const props = defineProps<{ userId: string }>();

// 与后端 WEIGHT_RULE_PROMOTE_THRESHOLD 保持一致：触发次数达到该值视为强规则
const STRONG_THRESHOLD = 3;

const rules = ref<MemoryRule[]>([]);
const loading = ref(false);
const error = ref('');
const filter = ref<'all' | 'active' | 'inactive'>('all');
const busyId = ref<number | null>(null);
const confirmId = ref<number | null>(null);
const notice = ref('');

const SOURCE_LABEL: Record<string, string> = {
  explicit_feedback: '用户纠正',
  self_mined: '自动挖掘',
};

const activeCount = computed(() => rules.value.filter((r) => r.active).length);
const FILTERS = computed(() => [
  ['all', tx('全部'), rules.value.length], ['active', tx('启用'), activeCount.value], ['inactive', tx('停用'), rules.value.length - activeCount.value],
] as const);
const visibleRules = computed(() => {
  if (filter.value === 'active') return rules.value.filter((r) => r.active);
  if (filter.value === 'inactive') return rules.value.filter((r) => !r.active);
  return rules.value;
});

function agentLabel(name: string): string {
  return name === 'ALL' ? tx('全部角色') : agentShortLabel(name);
}

function formatTime(ts: string): string {
  return ts ? ts.slice(0, 16).replace('T', ' ') : '-';
}

async function load() {
  loading.value = true;
  error.value = '';
  try {
    const res = await apiFetch(
      `${API_BASE}/api/v1/memory/rules?user_id=${encodeURIComponent(props.userId)}&include_inactive=true`,
    );
    const data = await res.json();
    if (!data.success) throw new Error(data.error || tx('加载失败'));
    rules.value = data.rules || [];
  } catch (e) {
    error.value = tx('加载规则失败：{0}', friendlyError(e));
  } finally {
    loading.value = false;
  }
}

async function toggle(rule: MemoryRule) {
  busyId.value = rule.id;
  notice.value = '';
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/memory/rules/${rule.id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_id: props.userId, active: !rule.active }),
    });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || tx('操作失败'));
    rule.active = !rule.active;
    notice.value = rule.active ? tx('已启用，下次分析起生效') : tx('已停用，下次分析起不再生效');
  } catch (e) {
    notice.value = tx('操作失败：{0}', friendlyError(e));
  } finally {
    busyId.value = null;
  }
}

async function remove(rule: MemoryRule) {
  busyId.value = rule.id;
  notice.value = '';
  try {
    const res = await apiFetch(
      `${API_BASE}/api/v1/memory/rules/${rule.id}?user_id=${encodeURIComponent(props.userId)}`,
      { method: 'DELETE' },
    );
    const data = await res.json();
    if (!data.success) throw new Error(data.error || tx('删除失败'));
    rules.value = rules.value.filter((r) => r.id !== rule.id);
    notice.value = tx('已删除');
  } catch (e) {
    notice.value = tx('删除失败：{0}', friendlyError(e));
  } finally {
    busyId.value = null;
    confirmId.value = null;
  }
}

watch(() => props.userId, load);
onMounted(load);
</script>

<template>
  <div class="view">
    <div class="pad">
      <p class="mute intro">{{ tx('在分析结果下点“纠正”会生成规则。启用的规则会写进对应角色的提示词，下次分析起生效。') }}</p>
      <div class="flex">
        <div class="tabs" role="tablist" :aria-label="tx('筛选')">
          <button v-for="[id, label, n] in FILTERS" :key="id" type="button" role="tab" :aria-selected="filter === id" @click="filter = id"><i class="dot" />{{ label }} {{ n }}</button>
        </div>
        <span v-if="notice" class="small mute push" role="status">{{ notice }}</span>
        <button type="button" class="btn slim" :class="{ push: !notice }" :disabled="loading" @click="load">{{ loading ? tx('更新中') : tx('刷新') }}</button>
      </div>

      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <p v-else-if="loading && !rules.length" class="flex mute"><i class="dot run" />{{ tx('正在读取') }}</p>
      <p v-else-if="!visibleRules.length" class="mute">{{ rules.length ? tx('这个筛选下没有规则。') : tx('还没有规则。') }}</p>

      <ul v-else>
        <li v-for="r in visibleRules" :key="r.id" :class="{ off: !r.active }">
          <label class="tick"><input type="checkbox" :checked="r.active" :disabled="busyId === r.id" :aria-label="r.active ? tx('停用规则') : tx('启用规则')" @click.prevent="toggle(r)" /></label>
          <div>
            <p>{{ r.rule_text }}</p>
            <p class="small mute">{{ tx('{0}，{1}，触发 {2} 次', agentLabel(r.agent_name), tx(SOURCE_LABEL[r.source] || r.source), r.trigger_count) }}<template v-if="r.active && r.trigger_count >= STRONG_THRESHOLD">{{ tx('（强规则）') }}</template>，{{ formatTime(r.created_at) }}</p>
          </div>
          <span v-if="confirmId === r.id" class="flex"><button type="button" class="btn slim" :disabled="busyId === r.id" @click="remove(r)">{{ tx('确认删除') }}</button><button type="button" class="quiet" @click="confirmId = null">{{ tx('取消') }}</button></span>
          <button v-else type="button" class="quiet" @click="confirmId = r.id">{{ tx('删除') }}</button>
        </li>
      </ul>
    </div>
  </div>
</template>

<style scoped>
.intro { margin-bottom: 18px; }
.pad > p:not(.intro), ul { margin-top: 20px; }
li { list-style: none; display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: 14px; align-items: center; padding: 12px 0; border-bottom: 1px solid var(--line); overflow-wrap: anywhere; }
.off p:first-child { color: var(--mute); }
</style>

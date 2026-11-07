<script setup lang="ts">
/**
 * Agent 选择器：自动（语义路由）/ 手动单选 / 多选。
 * 选中结果通过 v-model:selected 同步给 App.vue，随聊天请求以 agents 字段发给后端
 * （后端契约：agents 缺省 = 语义选择；显式名单 = 硬路由）。
 */
import { ref, onMounted } from 'vue';
import { API_BASE, apiFetch } from '../utils/api';
import { agentLabel } from '../utils/agents';

const selected = defineModel<string[]>('selected', { default: () => [] });

defineProps<{ disabled?: boolean }>();

interface AgentInfo {
  name: string;
  description: string;
  builtin: boolean;
}

const agents = ref<AgentInfo[]>([]);
const loadError = ref('');

function isActive(name: string): boolean {
  return selected.value.includes(name);
}

function toggleAuto() {
  selected.value = [];
}

function toggle(name: string) {
  const next = selected.value.filter((n) => n !== name);
  if (next.length === selected.value.length) next.push(name); // 未选中 → 加入（支持多选）
  selected.value = next;
}

onMounted(async () => {
  try {
    const res = await apiFetch(`${API_BASE}/api/v1/agents`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const body = await res.json();
    agents.value = (body.agents ?? []) as AgentInfo[];
  } catch (e) {
    loadError.value = 'Agent 列表加载失败（自动模式仍可用）';
  }
});
</script>

<template>
  <div class="agent-picker" role="group" aria-label="Agent 选择">
    <button
      type="button"
      class="chip"
      :class="{ active: selected.length === 0 }"
      :disabled="disabled"
      title="由系统根据你的问题自动选择合适的 Agent（可多选组合）"
      @click="toggleAuto"
    >
      自动
    </button>
    <button
      v-for="a in agents"
      :key="a.name"
      type="button"
      class="chip"
      :class="{ active: isActive(a.name) }"
      :disabled="disabled"
      :title="a.description"
      @click="toggle(a.name)"
    >
      {{ agentLabel(a.name) }}
    </button>
    <span v-if="loadError" class="muted small">{{ loadError }}</span>
    <span v-else-if="selected.length > 1" class="muted small">已选 {{ selected.length }} 个，将按多 Agent 投票执行</span>
  </div>
</template>

<style scoped>
.agent-picker {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.4rem;
  padding: 0 0.35rem 0.45rem;
}

.chip {
  padding: 0.22rem 0.7rem;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: transparent;
  color: rgba(255, 255, 255, 0.6);
  font-size: 0.78rem;
  cursor: pointer;
  transition: border-color 0.15s, color 0.15s, background 0.15s;
}

.chip:hover:not(:disabled) {
  border-color: rgba(251, 191, 36, 0.5);
  color: rgba(255, 255, 255, 0.85);
}

.chip.active {
  border-color: rgba(251, 191, 36, 0.75);
  color: #fbbf24;
  background: rgba(251, 191, 36, 0.1);
}

.chip:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.muted {
  color: rgba(255, 255, 255, 0.4);
}

.small {
  font-size: 0.72rem;
}
</style>

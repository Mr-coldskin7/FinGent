<script setup lang="ts">
/**
 * Agent 选择器：自动（语义路由）/ 手动单选 / 多选。
 * 选中结果通过 v-model:selected 同步给 App.vue，随聊天请求以 agents 字段发给后端
 * （后端契约：agents 缺省 = 语义选择；显式名单 = 硬路由）。
 */
import { ref, onMounted } from 'vue';
import { agentLabel } from '../utils/agents';
import { agents, loadAgents, loadWorkflows, workflows } from '../utils/studio';
import AgentAvatar from './studio/AgentAvatar.vue';

const selected = defineModel<string[]>('selected', { default: () => [] });
/** 选用的工作流 id；选用后由工作流决定角色和先后，不再看单独勾选的角色 */
const workflow = defineModel<string>('workflow', { default: '' });
const emit = defineEmits<{ edit: [] }>();

defineProps<{ disabled?: boolean }>();

const loadError = ref('');

function isActive(name: string): boolean {
  return !workflow.value && selected.value.includes(name);
}

function toggleAuto() {
  workflow.value = '';
  selected.value = [];
}

function toggle(name: string) {
  workflow.value = '';
  const next = selected.value.filter((n) => n !== name);
  if (next.length === selected.value.length) next.push(name); // 未选中 → 加入（支持多选）
  selected.value = next;
}

onMounted(async () => {
  try {
    await loadAgents();
  } catch {
    loadError.value = 'Agent 列表加载失败（自动模式仍可用）';
    return;
  }
  try {
    await loadWorkflows();
    // 之前选用的工作流可能已被删除
    if (!workflows.value.some((w) => w.id === workflow.value)) workflow.value = '';
  } catch {
    loadError.value = '工作流加载失败';
  }
});
</script>

<template>
  <div class="agent-picker" role="group" aria-label="Agent 选择">
    <button
      type="button"
      class="chip"
      :class="{ active: !workflow && selected.length === 0 }"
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
      <AgentAvatar :name="a.name" :size="22" />{{ agentLabel(a.name) }}
    </button>
    <span v-if="loadError" class="muted small">{{ loadError }}</span>
    <span v-if="!workflow && selected.length > 1" class="muted small">已选 {{ selected.length }} 个，将按多 Agent 投票执行</span>
    <select v-if="workflows.length" v-model="workflow" aria-label="使用工作流" :disabled="disabled">
      <option value="">不使用工作流</option>
      <option v-for="w in workflows" :key="w.id" :value="w.id">工作流：{{ w.name }}</option>
    </select>
    <button type="button" class="chip" :disabled="disabled" @click="emit('edit')">编排</button>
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

.chip,
select {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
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

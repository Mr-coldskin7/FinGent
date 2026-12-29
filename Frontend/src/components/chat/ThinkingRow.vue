<script setup lang="ts">
/** 回答出来之前：说明现在到哪一步，每个角色各自的进度。 */
import { computed, onUnmounted, ref } from 'vue';
import { agentLabel } from '../../utils/agents';
import type { ChatProgress } from '../../utils/chat';
import VoteGrid, { type VoteRow } from '../dots/VoteGrid.vue';
import AgentAvatar from '../studio/AgentAvatar.vue';

const props = defineProps<{ progress: ChatProgress }>();
const now = ref(Date.now());
const timer = setInterval(() => (now.value = Date.now()), 1000);
onUnmounted(() => clearInterval(timer));

const STAGES: Record<string, string> = {
  start: '正在连接', preprocess: '正在理解问题', route: '正在选择角色', voting: '正在汇总投票', chat: '正在组织回答', clarify: '需要补充信息',
  screening: '正在看盘选股', debate: '正反双方正在辩论', stress_test: '正在做压力测试',
};
const seconds = computed(() => Math.max(0, Math.floor((now.value - props.progress.startedAt) / 1000)));
const seats = computed(() => props.progress.agents);
const text = computed(() => {
  if (props.progress.stage !== 'agents') return STAGES[props.progress.stage] ?? '正在分析';
  if (seats.value.length === 1) return `${agentLabel(seats.value[0]!.name)}正在分析`;
  return `${seats.value.filter((a) => a.status !== 'running').length}/${seats.value.length} 个角色已完成`;
});
const rows = computed<VoteRow[]>(() =>
  seats.value.map((a) => ({ ...a, note: a.status === 'running' ? '正在分析' : a.status === 'error' ? '未完成，不影响其他角色' : '' })),
);
</script>

<template>
  <div class="thinking">
    <AgentAvatar :name="seats.length === 1 ? seats[0]!.name : ''" :size="52" mood="busy" />
    <div class="body">
      <p class="mute" role="status">{{ text }}，已用 {{ seconds }} 秒</p>
      <VoteGrid v-if="seats.length > 1" :rows="rows" />
    </div>
  </div>
</template>

<style scoped>
.thinking { display: flex; gap: 16px; }
.body { flex: 1; min-width: 0; padding-top: 12px; }
.votes { margin-top: 18px; }
@media (max-width: 720px) { .thinking { flex-direction: column; gap: 4px; } }
</style>

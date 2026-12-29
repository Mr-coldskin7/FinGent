<script setup lang="ts">
/** 回答出来之前：说明现在到哪一步，每个角色各自的进度。 */
import { tx } from '../../utils/i18n';
import { computed, onUnmounted, ref } from 'vue';
import { agentLabel } from '../../utils/agents';
import type { ChatProgress } from '../../utils/chat';
import ProcessLog from '../dots/ProcessLog.vue';
import ThoughtBox from '../dots/ThoughtBox.vue';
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
const seats = computed(() => props.progress.seats);
const text = computed(() => {
  if (props.progress.stage !== 'agents') return tx(STAGES[props.progress.stage] ?? '正在分析');
  if (seats.value.length === 1) return tx('{0}：{1}', agentLabel(seats.value[0]!.name), seats.value[0]!.doing || tx('正在分析'));
  return tx('{0}/{1} 个角色已完成', seats.value.filter((a) => a.status !== 'running').length, seats.value.length);
});
/** 是否还在工作：后端每 15 秒至少报一次平安 */
const health = computed(() => {
  const silent = Math.floor((now.value - props.progress.heardAt) / 1000);
  if (silent > 40) return tx('后端已经 {0} 秒没有响应，可以停止后重试', silent);
  const idle = Math.floor((now.value - props.progress.activeAt) / 1000);
  return idle >= 15 ? tx('连接正常，{0} 秒没有新动作，多半在等模型回复', idle) : '';
});
const rows = computed<VoteRow[]>(() =>
  seats.value.map((a) => ({ ...a, note: a.status === 'running' ? a.doing || tx('正在分析') : a.status === 'error' ? tx('未完成，不影响其他角色') : '' })),
);
</script>

<template>
  <div class="thinking">
    <AgentAvatar :name="seats.length === 1 ? seats[0]!.name : ''" :size="52" mood="busy" />
    <div class="body">
      <p class="mute" role="status">{{ tx('{0}，已用 {1} 秒', text, seconds) }}</p>
      <p v-if="health" class="small mute">{{ health }}</p>
      <VoteGrid v-if="seats.length > 1" :rows="rows" />
      <details v-if="progress.log.length" class="fold" open>
        <summary class="small">{{ tx('实时过程，{0} 步', progress.log.length) }}</summary>
        <ProcessLog :log="progress.log" running />
      </details>
      <ThoughtBox :thoughts="progress.thoughts" running />
    </div>
  </div>
</template>

<style scoped>
.thinking { display: flex; gap: 16px; }
.body { flex: 1; min-width: 0; padding-top: 12px; }
.votes, .fold { margin-top: 14px; }
.fold :deep(.log) { max-height: 180px; }
@media (max-width: 720px) { .thinking { flex-direction: column; gap: 4px; } }
</style>

<script setup lang="ts">
import ThoughtBox from './dots/ThoughtBox.vue';
import { tx } from '../utils/i18n';
import { computed } from 'vue';
import type { Decision, Message } from '../types/index';
import { openedRun } from '../utils/runs';
import { verdictOf, voteLabel } from '../utils/chat';
import CitationBox from './CitationBox.vue';
import DecisionCard from './DecisionCard.vue';
import MarkdownRender from './MarkdownRender.vue';
import TraceList from './chat/TraceList.vue';
import HundredDots from './dots/HundredDots.vue';
import VoteGrid, { type VoteRow } from './dots/VoteGrid.vue';
import AgentAvatar from './studio/AgentAvatar.vue';

const props = defineProps<{ message: Message }>();
const emit = defineEmits<{ answer: [text: string] }>();

const verdict = computed(() => verdictOf(props.message));
const decisions = computed<Decision[]>(() => props.message.data?.decisions ?? []);
const rows = computed<VoteRow[]>(() => decisions.value.map((d, i) => ({ name: d.agent || tx('角色 {0}', i + 1), vote: d.vote, status: 'done' as const })));
const pct = (v: number | undefined) => `${Math.round((v ?? 0) * 100)}%`;
const mood = computed(() => (props.message.failed ? 'sad' : 'idle'));
</script>

<template>
  <div v-if="message.role === 'user'" class="me">{{ message.content }}</div>

  <div v-else class="answer">
    <AgentAvatar :name="message.multi ? '' : message.agentName" :size="52" :mood="mood" />
    <div class="body">
      <p v-if="message.failed" class="fault">{{ message.content }}</p>

      <template v-else-if="message.isClarification">
        <p>{{ message.content }}</p>
        <div v-if="message.options?.length" class="flex options">
          <button v-for="o in message.options" :key="o" type="button" class="btn slim" @click="emit('answer', o)">{{ o }}</button>
        </div>
      </template>

      <template v-else-if="message.multi && decisions.length">
        <template v-if="verdict">
          <p class="mute">{{ tx('{0}{1} 个角色投票', message.stock ? `${message.stock}${tx('，')}` : '', decisions.length) }}</p>
          <h2>{{ voteLabel(verdict.vote) }}</h2>
          <p class="reason">{{ verdict.reason }}</p>
          <div class="size">
            <HundredDots :direct="verdict.position" />
            <div>
              <p>{{ tx('建议仓位') }} <span class="num">{{ pct(verdict.position) }}</span></p>
              <p>{{ tx('置信度') }} <span class="num">{{ pct(verdict.confidence) }}</span></p>
              <p class="small mute">{{ tx('每个圆点代表 1% 仓位') }}</p>
            </div>
          </div>
        </template>
        <VoteGrid :rows="rows">
          <template #default="{ index }">
            <details>
              <summary>{{ tx('理由，仓位 {0}，置信度 {1}', pct(decisions[index]!.target_position_pct), pct(decisions[index]!.confidence)) }}</summary>
              <MarkdownRender :content="decisions[index]!.reason || ''" :citations="decisions[index]!.citations" />
              <CitationBox v-if="decisions[index]!.citations" :citations="decisions[index]!.citations!" />
            </details>
          </template>
        </VoteGrid>
      </template>

      <DecisionCard v-for="(d, i) in message.multi ? [] : decisions" :key="i" :decision="d" />
      <p v-if="message.data?.portfolio_suggestion && !message.multi" class="reason">{{ message.data.portfolio_suggestion }}</p>

      <template v-if="message.content && !message.failed && !message.isClarification && !decisions.length">
        <MarkdownRender :content="message.content" :citations="message.citations" />
        <CitationBox v-if="message.citations" :citations="message.citations" />
      </template>

      <TraceList :steps="message.trace ?? []" />
      <ThoughtBox v-if="message.thoughts" :thoughts="message.thoughts" />
      <button v-if="message.raw?.run_id" type="button" class="quiet small run" @click="openedRun = message.raw!.run_id!">{{ tx('看完整运行过程') }}</button>
      <slot />
    </div>
  </div>
</template>

<style scoped>
.me { width: fit-content; max-width: 80%; margin-left: auto; background: var(--soft); border-radius: 20px; padding: 9px 18px; overflow-wrap: anywhere; white-space: pre-wrap; }
.answer { display: flex; gap: 16px; }
.body { flex: 1; min-width: 0; padding-top: 10px; overflow-wrap: anywhere; }
.reason { margin-top: 8px; white-space: pre-wrap; }
.run { display: block; margin-top: 14px; }
.options { margin-top: 12px; }
.size { display: flex; flex-wrap: wrap; align-items: center; gap: 16px 32px; margin: 20px 0 28px; }
summary { cursor: pointer; }
details :deep(.markdown-body) { color: var(--fg); padding: 8px 0; }
@media (max-width: 720px) { .answer { flex-direction: column; gap: 4px; } .body { padding-top: 0; width: 100%; } }
</style>

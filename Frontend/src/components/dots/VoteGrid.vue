<script setup lang="ts">
/** 投票点阵：一行一个角色，实心大点是它投的那一票；默认插槽放理由。 */
import { agentLabel } from '../../utils/agents';
import { tr, tx } from '../../utils/i18n';
import { VOTES } from '../../utils/risk';
import AgentAvatar from '../studio/AgentAvatar.vue';

export interface VoteRow {
  name: string;
  label?: string;
  vote?: string;
  status: 'running' | 'done' | 'error';
  /** 一句状态，例如“正在检索行情” */
  note?: string;
}
defineProps<{ rows: VoteRow[] }>();
defineSlots<{ default?(p: { row: VoteRow; index: number }): unknown }>();

const COLUMNS = ['STRONG_SELL', 'SELL', 'REDUCE', 'HOLD', 'BUY', 'STRONG_BUY'];
const MOOD = { running: 'busy', done: 'idle', error: 'sad' } as const;
</script>

<template>
  <div class="votes">
    <div class="cells head" aria-hidden="true"><span /><span v-for="c in COLUMNS" :key="c">{{ tx(VOTES[c]!) }}</span></div>
    <div v-for="(row, i) in rows" :key="row.name" class="seat">
      <div class="cells">
        <span class="who"><AgentAvatar :name="row.name" :size="44" :mood="MOOD[row.status]" /><span>{{ row.label ? tr(row.label) : agentLabel(row.name) }}</span></span>
        <span v-for="c in COLUMNS" :key="c" class="cell" :class="{ hit: row.status === 'done' && row.vote === c }" aria-hidden="true"><i /></span>
      </div>
      <div class="why">
        <p v-if="row.note"><i v-if="row.status === 'running'" class="dot run" />{{ row.note }}</p>
        <slot :row="row" :index="i" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.cells { display: grid; grid-template-columns: minmax(150px, 1fr) repeat(6, minmax(38px, 62px)); align-items: center; }
.head { font-size: 13px; color: var(--mute); text-align: center; line-height: 1.3; }
.who { display: flex; align-items: center; gap: 12px; min-width: 0; }
.who > span:last-child { min-width: 0; overflow-wrap: anywhere; line-height: 1.35; }
.cell { display: grid; place-items: center; }
.cell i { width: 5px; height: 5px; border-radius: 50%; background: var(--off); }
.hit i { width: 18px; height: 18px; background: var(--fg); }
.seat { padding: 6px 0; }
.why { padding-left: 56px; font-size: 13px; color: var(--mute); overflow-wrap: anywhere; }
.why p { display: flex; align-items: center; gap: 8px; }
@media (max-width: 720px) {
  .cells { grid-template-columns: minmax(96px, 1.6fr) repeat(6, 1fr); }
  .who { gap: 6px; font-size: 12px; }
  .who :deep(.avatar) { width: 26px !important; height: 26px !important; }
  .head { font-size: 11px; }
  .why { padding-left: 0; }
}
</style>

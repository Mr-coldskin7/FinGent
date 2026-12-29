<script setup lang="ts">
/** 一条结论：大字投票、置信度，仓位用 100 个圆点表示。 */
import { tx } from '../utils/i18n';
import { computed } from 'vue';
import type { Decision } from '../types/index';
import { voteLabel } from '../utils/chat';
import CitationBox from './CitationBox.vue';
import HundredDots from './dots/HundredDots.vue';
import MarkdownRender from './MarkdownRender.vue';

const props = defineProps<{ decision: Decision }>();
const pct = (v: number | undefined) => Math.round(Math.min(1, Math.max(0, v ?? 0)) * 100);
const position = computed(() => props.decision.target_position_pct);
</script>

<template>
  <article class="decision">
    <p v-if="decision.symbol" class="mute">{{ decision.symbol }}</p>
    <h2>{{ voteLabel(decision.vote) }}</h2>
    <MarkdownRender :content="decision.reason || ''" :citations="decision.citations" />
    <CitationBox v-if="decision.citations" :citations="decision.citations" />
    <div class="size">
      <HundredDots v-if="position != null" :direct="position" />
      <div>
        <p v-if="position != null">{{ tx('建议仓位') }} <span class="num">{{ pct(position) }}%</span></p>
        <p v-if="decision.confidence != null">{{ tx('置信度') }} <span class="num">{{ pct(decision.confidence) }}%</span></p>
        <p v-if="position != null" class="small mute">{{ tx('每个圆点代表 1% 仓位') }}</p>
      </div>
    </div>
  </article>
</template>

<style scoped>
.decision + .decision { margin-top: 32px; }
h2 { margin-bottom: 10px; }
.size { display: flex; flex-wrap: wrap; align-items: center; gap: 16px 32px; margin-top: 18px; }
</style>

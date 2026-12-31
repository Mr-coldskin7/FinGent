<script setup lang="ts">
/** 选要看哪些种类的新闻；首页和推送各用一份。 */
import { tx } from '../utils/i18n';
import { NEWS_KINDS } from '../utils/mine';

const props = defineProps<{ chosen: string[]; without?: string[]; label: string }>();
const emit = defineEmits<{ change: [chosen: string[]] }>();
const flip = (id: string) =>
  emit('change', NEWS_KINDS.map(([k]) => k).filter((k) => (k === id ? !props.chosen.includes(k) : props.chosen.includes(k))));
</script>

<template>
  <div class="kinds small" role="group" :aria-label="label">
    <template v-for="[id, name] in NEWS_KINDS" :key="id"><button v-if="!without?.includes(id)" type="button" class="pill" :aria-pressed="chosen.includes(id)" @click="flip(id)">{{ tx(name) }}</button></template>
    <slot />
  </div>
</template>

<style scoped>
.kinds { display: flex; flex-wrap: wrap; gap: 8px; }
.kinds :deep(.pill) { padding: 4px 12px; border: 1px solid var(--line); border-radius: 999px; color: var(--mute); }
.kinds :deep(.pill:hover) { border-color: var(--fg); }
.kinds :deep(.pill[aria-pressed="true"]) { background: var(--fg); border-color: var(--fg); color: var(--bg); }
</style>

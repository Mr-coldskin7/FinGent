<script setup lang="ts">
import { computed } from 'vue';
import { tx } from '../../utils/i18n';
import { LEVELS, type Level } from '../../utils/risk';

const props = defineProps<{ level: Level; text?: boolean }>();
const count = computed(() => ({ LOW: 1, MEDIUM: 2, HIGH: 3 })[props.level]);
</script>

<template>
  <span class="risk-dots" role="img" :aria-label="tx(LEVELS[level])">
    <i v-for="n in 3" :key="n" class="dot" :class="n <= count ? 'on' : 'off'" /><span v-if="text">{{ tx(LEVELS[level]) }}</span>
  </span>
</template>

<style scoped>
.risk-dots { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
span span { margin-left: 6px; }
</style>

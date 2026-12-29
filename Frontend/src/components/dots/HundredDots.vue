<script setup lang="ts">
/** 100 个圆点，每点代表组合的 1%：实心=直接，亮圈=间接。传入 0–1 的比例。 */
import { computed } from 'vue';

const props = defineProps<{ direct: number; indirect?: number }>();
const clamp = (v: number) => Math.min(100, Math.max(0, Math.round((v || 0) * 100)));
const solid = computed(() => clamp(props.direct));
const rings = computed(() => Math.min(100 - solid.value, clamp(props.indirect ?? 0)));
</script>

<template>
  <span class="hundred" aria-hidden="true">
    <i v-for="n in 100" :key="n" :class="{ direct: n <= solid, indirect: n > solid && n <= solid + rings }" />
  </span>
</template>

<style scoped>
.hundred { display: grid; grid-template-columns: repeat(20, 9px); gap: 6px; }
i { width: 9px; height: 9px; border-radius: 50%; border: 1.5px solid var(--off); }
.direct { background: var(--fg); border-color: var(--fg); }
.indirect { border-color: var(--fg); }
@media (max-width: 720px) {
  .hundred { grid-template-columns: repeat(20, 1fr); gap: 5px; width: 100%; max-width: 294px; }
  i { width: auto; aspect-ratio: 1; }
}
</style>

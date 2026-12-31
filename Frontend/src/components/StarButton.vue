<script setup lang="ts">
/** 收藏一条新闻、数据、日程或预警，之后在「我的」里找得到。 */
import { computed, ref } from 'vue';
import { tx } from '../utils/i18n';
import { starred, toggleStar, type StarItem } from '../utils/mine';

const props = defineProps<{ item: StarItem }>();
const on = computed(() => starred(props.item.kind, props.item.key));
const busy = ref(false);
async function toggle() {
  busy.value = true;
  await toggleStar(props.item);
  busy.value = false;
}
</script>

<template>
  <button type="button" class="star" :class="{ on }" :aria-pressed="on" :disabled="busy" :aria-label="tx('收藏：{0}', item.title)" :title="on ? tx('取消收藏') : tx('收藏')" @click.stop="toggle">
    <svg class="glyph" viewBox="0 0 24 24"><path d="M12 4l2.5 5.1 5.6.8-4 4 .9 5.6-5-2.7-5 2.7.9-5.6-4-4 5.6-.8z" /></svg>
  </button>
</template>

<style scoped>
.star { flex: none; display: inline-grid; place-items: center; width: 32px; height: 32px; border-radius: 50%; color: var(--mute); }
.star:hover { background: var(--soft); color: var(--fg); }
.on { color: var(--fg); }
.on path { fill: currentColor; }
</style>

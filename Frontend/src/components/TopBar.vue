<script setup lang="ts">
import { tx } from '../utils/i18n';
/** 页面标题。对话还没开始时只在窄屏留一个菜单按钮。 */
defineProps<{ title: string; bare?: boolean }>();
const emit = defineEmits<{ menu: [] }>();
</script>

<template>
  <header :class="{ bare }">
    <button type="button" class="icon-btn menu" :aria-label="tx('打开菜单')" @click="emit('menu')">
      <svg class="glyph" viewBox="0 0 24 24"><path d="M4 8h16M4 16h16" /></svg>
    </button>
    <template v-if="!bare">
      <span class="name" :title="title">{{ title }}</span>
      <slot />
    </template>
  </header>
</template>

<style scoped>
header { flex: none; display: flex; align-items: center; gap: 12px; min-height: 60px; padding: 0 20px 0 32px; }
.name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.menu { display: none; }
.bare { display: none; }
@media (max-width: 720px) {
  header, .bare { display: flex; padding: 0 10px; }
  .menu { display: inline-grid; }
}
</style>

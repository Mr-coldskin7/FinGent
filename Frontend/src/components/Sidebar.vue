<script setup lang="ts">
import { VIEWS, type View } from '../utils/views';

defineProps<{ current: View; open: boolean }>();
const emit = defineEmits<{ go: [view: View]; close: [] }>();
const views = Object.entries(VIEWS) as [View, string][];
</script>

<template>
  <div v-if="open" class="veil" @click="emit('close')" />
  <aside class="side" :class="{ open }">
    <div class="brand">FinGent</div>
    <nav>
      <button v-for="[id, title] in views" :key="id" type="button" :class="{ last: id === 'settings' }" :aria-current="current === id ? 'page' : undefined" @click="emit('go', id)">
        <i class="dot" />{{ title }}
      </button>
    </nav>
    <p class="small mute">AI 分析仅供参考，不构成投资建议</p>
  </aside>
</template>

<style scoped>
.side { width: 208px; flex: none; border-right: 1px solid var(--line); padding: 18px 12px; display: flex; flex-direction: column; background: var(--bg); overflow-y: auto; }
.brand { font: 400 26px/1.2 var(--serif); padding: 0 12px 20px; }
nav { flex: 1; display: flex; flex-direction: column; gap: 2px; }
button { display: flex; align-items: center; gap: 12px; flex: none; min-height: 40px; padding: 0 12px; border-radius: 10px; color: var(--mute); white-space: nowrap; }
.dot { width: 7px; height: 7px; border-color: var(--off); }
button:hover { color: var(--fg); }
[aria-current] { color: var(--fg); background: var(--soft); }
[aria-current] .dot { background: var(--fg); border-color: var(--fg); }
.last { margin-top: auto; }
p { flex: none; padding: 14px 12px 0; }
.veil { display: none; }
@media (max-width: 720px) {
  .side { position: fixed; inset: 0 auto 0 0; z-index: 30; transform: translateX(-100%); visibility: hidden; transition: transform 0.2s, visibility 0.2s; }
  .side.open { transform: none; visibility: visible; }
  .veil { display: block; position: fixed; inset: 0; z-index: 29; background: rgba(0, 0, 0, 0.6); }
}
</style>

<script setup lang="ts">
import { ref } from 'vue';
import { tx } from '../utils/i18n';
import { lang } from '../utils/i18n';
import type { Saved } from '../utils/history';
import { signOut } from '../utils/account';
import { theme, toggleTheme } from '../utils/theme';
import { VIEWS, type View } from '../utils/views';
import SentinelState from './SentinelState.vue';

defineProps<{ current: View; open: boolean; chats: Saved[]; chat: string | null; username: string }>();
const emit = defineEmits<{ go: [view: View]; close: []; 'open-chat': [id: string]; 'remove-chat': [id: string] }>();
const views = (Object.entries(VIEWS) as [View, string][]).filter(([id]) => id !== 'settings');
const asking = ref('');
</script>

<template>
  <div v-if="open" class="veil" @click="emit('close')" />
  <aside class="side" :class="{ open }">
    <div class="brand">FinGent</div>
    <nav>
      <button v-for="[id, title] in views" :key="id" type="button" :aria-current="current === id ? 'page' : undefined" @click="emit('go', id)">
        <i class="dot" />{{ tx(title) }}
      </button>
    </nav>
    <section v-if="chats.length" class="past small">
      <h3 class="mute">{{ tx('历史对话') }}</h3>
      <div v-for="c in chats" :key="c.id" class="chat" :class="{ now: c.id === chat }">
        <button type="button" class="name" :title="c.title" @click="emit('open-chat', c.id)">{{ c.title }}</button>
        <button v-if="asking !== c.id" type="button" class="drop" :aria-label="tx('删除“{0}”', c.title)" @click="asking = c.id">×</button>
        <button v-else type="button" class="drop sure" @click="emit('remove-chat', c.id)" @blur="asking = ''">{{ tx('删除') }}</button>
      </div>
    </section>
    <nav class="last">
      <button type="button" :aria-current="current === 'settings' ? 'page' : undefined" @click="emit('go', 'settings')"><i class="dot" />{{ tx(VIEWS.settings) }}</button>
    </nav>
    <SentinelState @click="emit('go', 'risk')" />
    <div v-if="username" class="me small">
      <span :title="username">{{ username }}</span><button type="button" class="quiet" @click="signOut">{{ tx('退出登录') }}</button>
    </div>
    <div class="tools small">
      <button type="button" :aria-label="lang === 'zh' ? 'Switch to English' : tx('切换到中文')" @click="lang = lang === 'zh' ? 'en' : 'zh'">{{ lang === 'zh' ? 'English' : tx('中文') }}</button>
      <button type="button" :aria-label="theme === 'dark' ? tx('切换到白色主题') : tx('切换到黑色主题')" @click="toggleTheme">
        <svg class="glyph" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8" /><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor" /></svg>{{ theme === 'dark' ? tx('白色') : tx('黑色') }}
      </button>
    </div>
    <p class="small mute">{{ tx('AI 分析仅供参考，不构成投资建议') }}</p>
  </aside>
</template>

<style scoped>
.side { width: 208px; flex: none; border-right: 1px solid var(--line); padding: 18px 12px; display: flex; flex-direction: column; background: var(--bg); overflow-y: auto; }
.brand { font: 400 26px/1.2 var(--serif); padding: 0 12px 20px; }
nav { flex: none; display: flex; flex-direction: column; gap: 2px; }
nav button { display: flex; align-items: center; gap: 12px; flex: none; min-height: 40px; padding: 0 12px; border-radius: 10px; color: var(--mute); white-space: nowrap; }
.dot { width: 7px; height: 7px; border-color: var(--off); }
nav button:hover { color: var(--fg); }
[aria-current] { color: var(--fg); background: var(--soft); }
[aria-current] .dot { background: var(--fg); border-color: var(--fg); }
.last { margin: auto 0 6px; padding-top: 10px; }
.past { flex: 0 1 auto; min-height: 90px; margin-top: 18px; overflow-y: auto; }
.past h3 { padding: 0 12px 4px; font-size: 13px; font-weight: 400; }
.chat { display: flex; align-items: center; border-radius: 10px; color: var(--mute); }
.chat:hover, .chat.now { background: var(--soft); color: var(--fg); }
.chat .name { flex: 1; min-width: 0; padding: 6px 0 6px 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.drop { padding: 6px 10px; color: var(--mute); opacity: 0; }
.chat:hover .drop, .drop:focus-visible, .sure { opacity: 1; }
.drop:hover { color: var(--fg); }
@media (hover: none) { .drop { opacity: 1; } }
.me { flex: none; display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 8px 12px; }
.me span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.me button { flex: none; }
.tools { display: flex; gap: 4px; padding: 4px; }
.tools button { display: flex; align-items: center; gap: 6px; min-height: 34px; padding: 0 8px; border-radius: 10px; color: var(--mute); }
.tools button:hover { color: var(--fg); background: var(--soft); }
p { flex: none; padding: 6px 12px 0; }
.veil { display: none; }
@media (max-width: 720px) {
  .side { position: fixed; inset: 0 auto 0 0; z-index: 30; transform: translateX(-100%); visibility: hidden; transition: transform 0.2s, visibility 0.2s; }
  .side.open { transform: none; visibility: visible; }
  .veil { display: block; position: fixed; inset: 0; z-index: 29; background: rgba(0, 0, 0, 0.6); }
}
</style>

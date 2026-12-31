<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import { lang, tx } from '../utils/i18n';
import type { Saved } from '../utils/history';
import { signOut } from '../utils/account';
import { theme, toggleTheme } from '../utils/theme';
import { VIEWS, type View } from '../utils/views';
import SentinelState from './SentinelState.vue';

const props = defineProps<{ current: View; open: boolean; chats: Saved[]; failed?: boolean; chat: string | null; username: string }>();
const emit = defineEmits<{ go: [view: View]; close: []; 'new-chat': []; 'open-chat': [id: string]; 'remove-chat': [id: string] }>();
const asking = ref('');

const MAIN: View[] = ['market', 'mine', 'risk'];
const TOOLS: View[] = ['studio', 'backtest', 'runs'];
const REST: View[] = ['eval', 'rules'];
const ICONS: Partial<Record<View, string>> = {
  market: 'M4 19V5M4 19h16M8 15l3.5-4 3 2.5L20 8',
  mine: 'M12 4l2.5 5.1 5.6.8-4 4 .9 5.6-5-2.7-5 2.7.9-5.6-4-4 5.6-.8z',
  risk: 'M12 3l7 3v5c0 4.6-3 8.2-7 10-4-1.8-7-5.4-7-10V6zM12 8.5v4M12 15.8v.1',
  studio: 'M4 5h6v5H4zM14 14h6v5h-6zM7 10v3.5a3 3 0 0 0 3 3h4',
  backtest: 'M4.5 12a7.5 7.5 0 1 0 2.4-5.5M4.5 4v3.5H8M12 8v4.2l2.8 1.8',
  runs: 'M9 6h11M9 12h11M9 18h11M4.5 6v.1M4.5 12v.1M4.5 18v.1',
  eval: 'M5 12.5l4.5 4.5L19 7.5',
  rules: 'M7 4h10v16H7zM10 9h4M10 13h4',
};
/** The two seldom used pages stay folded away, unless one of them is open */
const more = ref(false);
watch(() => props.current, (v) => { if (REST.includes(v)) more.value = true; }, { immediate: true });

/** Icons only, on wide screens */
const slim = ref(localStorage.getItem('fingent.sidebar') === 'slim');
watch(slim, (on) => localStorage.setItem('fingent.sidebar', on ? 'slim' : 'full'));
const groups = computed(() => [
  { title: '', views: MAIN },
  { title: '工具', views: more.value ? [...TOOLS, ...REST] : TOOLS },
]);
</script>

<template>
  <div v-if="open" class="veil" @click="emit('close')" />
  <aside class="side" :class="{ open, rail: slim && !open }">
    <div class="brand">
      <span>FinGent</span>
      <button type="button" class="icon-btn toggle" :aria-label="slim ? tx('展开侧边栏') : tx('收起侧边栏')" :title="slim ? tx('展开侧边栏') : tx('收起侧边栏')" @click="slim = !slim">
        <svg class="glyph" viewBox="0 0 24 24"><path d="M4 5h16v14H4zM9.5 5v14" /></svg>
      </button>
    </div>
    <button type="button" class="row fresh" :aria-current="current === 'chat' && !chat ? 'page' : undefined" :title="tx('新对话')" @click="emit('new-chat')">
      <svg class="glyph" viewBox="0 0 24 24"><path d="M12 5v14M5 12h14" /></svg><span>{{ tx('新对话') }}</span>
    </button>
    <nav v-for="g in groups" :key="g.title">
      <h3 v-if="g.title" class="mute">{{ tx(g.title) }}</h3>
      <button v-for="id in g.views" :key="id" type="button" class="row" :aria-current="current === id ? 'page' : undefined" :title="tx(VIEWS[id])" @click="emit('go', id)">
        <svg class="glyph" viewBox="0 0 24 24"><path :d="ICONS[id]" /></svg><span>{{ tx(VIEWS[id]) }}</span>
      </button>
      <button v-if="g.title" type="button" class="row" :title="more ? tx('收起') : tx('更多')" :aria-expanded="more" data-test="more" @click="more = !more">
        <svg class="glyph" viewBox="0 0 24 24"><path v-if="more" d="M6 14.5l6-6 6 6" /><path v-else d="M5.5 12h.1M12 12h.1M18.5 12h.1" stroke-width="2.6" /></svg><span>{{ more ? tx('收起') : tx('更多') }}</span>
      </button>
    </nav>
    <section class="past">
      <h3 class="mute">{{ tx('历史对话') }}</h3>
      <p v-if="failed" class="fault">{{ tx('历史记录暂时读不到') }}</p>
      <p v-else-if="!chats.length" class="mute">{{ tx('聊过的内容会保存在这里') }}</p>
      <div v-for="c in chats" :key="c.id" class="chat" :class="{ now: c.id === chat }">
        <button type="button" class="name" :title="c.title" @click="emit('open-chat', c.id)">{{ c.title }}</button>
        <button v-if="asking !== c.id" type="button" class="drop" :aria-label="tx('删除“{0}”', c.title)" @click="asking = c.id">×</button>
        <button v-else type="button" class="drop sure" @click="emit('remove-chat', c.id)" @blur="asking = ''">{{ tx('删除') }}</button>
      </div>
    </section>
    <footer>
      <SentinelState @click="emit('go', 'risk')" />
      <div class="tools">
        <button type="button" class="row" :aria-current="current === 'settings' ? 'page' : undefined" :title="tx(VIEWS.settings)" @click="emit('go', 'settings')">
          <svg class="glyph" viewBox="0 0 24 24"><path d="M4 7h9M17 7h3M4 17h3M11 17h9" /><circle cx="15" cy="7" r="2" /><circle cx="9" cy="17" r="2" /></svg><span>{{ tx(VIEWS.settings) }}</span>
        </button>
        <button type="button" class="icon-btn tool" :aria-label="lang === 'zh' ? 'Switch to English' : tx('切换到中文')" :title="lang === 'zh' ? 'English' : tx('中文')" @click="lang = lang === 'zh' ? 'en' : 'zh'">{{ lang === 'zh' ? 'EN' : tx('中') }}</button>
        <button type="button" class="icon-btn tool" :aria-label="theme === 'dark' ? tx('切换到白色主题') : tx('切换到黑色主题')" @click="toggleTheme">
          <svg class="glyph" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8" /><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor" /></svg>
        </button>
      </div>
      <div v-if="username" class="me small mute">
        <span :title="username">{{ username }}</span><button type="button" class="quiet" @click="signOut">{{ tx('退出登录') }}</button>
      </div>
    </footer>
  </aside>
</template>

<style scoped>
.side { width: 216px; flex: none; border-right: 1px solid var(--line); padding: 14px 10px 10px; display: flex; flex-direction: column; background: var(--bg); overflow: hidden auto; }
.brand { display: flex; align-items: center; justify-content: space-between; padding: 0 2px 14px 10px; font: 400 24px/1.2 var(--serif); }
.toggle { width: 32px; height: 32px; color: var(--mute); }
.toggle:hover { color: var(--fg); }
.row { display: flex; align-items: center; gap: 11px; width: 100%; flex: none; min-height: 36px; padding: 0 10px; border-radius: 9px; font-size: 14px; color: var(--mute); white-space: nowrap; }
.row:hover { color: var(--fg); background: var(--soft); }
.row .glyph { flex: none; }
.row[aria-current] { color: var(--fg); background: var(--soft); }
.fresh { color: var(--fg); margin-bottom: 4px; }
nav { flex: none; display: flex; flex-direction: column; gap: 1px; }
h3 { padding: 16px 10px 5px; font-size: 12px; font-weight: 400; }
.past { flex: 1 1 0; min-height: 110px; overflow-y: auto; font-size: 13px; }
.past h3 { position: sticky; top: 0; background: var(--bg); }
.past p { padding: 2px 10px; }
.chat { display: flex; align-items: center; border-radius: 9px; color: var(--mute); }
.chat:hover, .chat.now { background: var(--soft); color: var(--fg); }
.chat .name { flex: 1; min-width: 0; padding: 6px 0 6px 10px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.drop { padding: 6px 10px; color: var(--mute); opacity: 0; }
.chat:hover .drop, .drop:focus-visible, .sure { opacity: 1; }
.drop:hover { color: var(--fg); }
@media (hover: none) { .drop { opacity: 1; } }
footer { flex: none; margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--line); }
.tools { display: flex; align-items: center; gap: 2px; }
.tools .row { flex: 1; width: auto; }
.tool { width: 34px; height: 34px; font-size: 12px; color: var(--mute); }
.tool:hover { color: var(--fg); }
.me { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 6px 10px 0; }
.me span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.me button { flex: none; }
.veil { display: none; }
.rail { width: 60px; }
.rail .brand { justify-content: center; padding: 0 0 14px; }
.rail :is(.brand > span, .row span, h3, .past > *, .me, .tool) { display: none; }
.rail :deep(.line) { display: none; }
.rail .row { justify-content: center; padding: 0; }
.rail nav + nav { margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--line); }
@media (max-width: 720px) {
  .side { position: fixed; inset: 0 auto 0 0; z-index: 30; width: 250px; transform: translateX(-100%); visibility: hidden; transition: transform 0.2s, visibility 0.2s; }
  .side.open { transform: none; visibility: visible; }
  .toggle { display: none; }
  .veil { display: block; position: fixed; inset: 0; z-index: 29; background: rgba(0, 0, 0, 0.6); }
}
</style>

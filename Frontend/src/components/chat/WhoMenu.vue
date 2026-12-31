<script setup lang="ts">
/** 发送键左边的选择：自动、指定角色，或者用一个存好的工作流。 */
import { onMounted, onUnmounted, ref } from 'vue';
import { agentLabel } from '../../utils/agents';
import { tx } from '../../utils/i18n';
import { agents, loadWorkflows, workflows } from '../../utils/studio';

const selected = defineModel<string[]>('selected', { required: true });
/** 选用工作流后由它决定角色和先后，不再看单独勾选的角色 */
const workflow = defineModel<string>('workflow', { required: true });
/** roles：菜单里也列出角色。首页下面已经有一排，就不重复 */
defineProps<{ label: string; roles?: boolean; disabled?: boolean }>();
const emit = defineEmits<{ edit: [] }>();

const open = ref(false);
const root = ref<HTMLElement>();
/** 哪边空间大往哪边开，高度不超出屏幕 */
const place = ref<Record<string, string>>({});
function show() {
  open.value = !open.value;
  const box = root.value?.getBoundingClientRect();
  if (!open.value || !box) return;
  const above = box.top - 28, below = innerHeight - box.bottom - 28;
  place.value = below > above ? { top: 'calc(100% + 12px)', maxHeight: `${Math.min(440, below)}px` } : { bottom: 'calc(100% + 12px)', maxHeight: `${Math.min(440, above)}px` };
}
const short = (name: string) => agentLabel(name).replace(/ ?[（(].*[）)]$/, '');
const has = (name: string) => !workflow.value && selected.value.includes(name);
function auto() {
  workflow.value = '';
  selected.value = [];
  open.value = false;
}
/** 角色可以多选，所以菜单不关 */
function toggle(name: string) {
  selected.value = has(name) ? selected.value.filter((n) => n !== name) : [...(workflow.value ? [] : selected.value), name];
  workflow.value = '';
}
function use(id: string) {
  workflow.value = id;
  selected.value = [];
  open.value = false;
}
const outside = (e: Event) => {
  if (!root.value?.contains(e.target as Node)) open.value = false;
};
onMounted(async () => {
  document.addEventListener('pointerdown', outside);
  try {
    await loadWorkflows();
    // 之前选用的工作流可能已被删除
    if (!workflows.value.some((w) => w.id === workflow.value)) workflow.value = '';
  } catch {
    // 自动和角色仍然可用
  }
});
onUnmounted(() => document.removeEventListener('pointerdown', outside));
</script>

<template>
  <div ref="root" class="who" @keydown.esc.stop="open = false">
    <button type="button" class="pick" :disabled="disabled" aria-haspopup="menu" :aria-expanded="open" :title="tx('由谁来回答')" @click="show"><span>{{ label || tx('自动') }}</span><svg class="glyph" viewBox="0 0 24 24"><path d="M7 10l5 5 5-5" /></svg></button>
    <div v-if="open" class="menu" :style="place" role="menu" :aria-label="tx('由谁来回答')">
      <button type="button" role="menuitemradio" :aria-checked="!workflow && !selected.length" @click="auto"><i class="dot" /><span>{{ tx('自动') }}<span class="small mute">{{ tx('按你的问题自动选择合适的角色') }}</span></span></button>
      <p class="small mute">{{ tx('我的工作流') }}</p>
      <button v-for="w in workflows" :key="w.id" type="button" role="menuitemradio" :aria-checked="workflow === w.id" @click="use(w.id)"><i class="dot" /><span>{{ w.name }}</span></button>
      <button type="button" role="menuitem" class="more" @click="(open = false), emit('edit')"><span class="quiet">{{ workflows.length ? tx('新建或编辑工作流') : tx('新建工作流') }}</span></button>
      <p v-if="roles" class="small mute">{{ tx('指定角色，可以多选') }}</p>
      <button v-for="a in roles ? agents : []" :key="a.name" type="button" role="menuitemcheckbox" :aria-checked="has(a.name)" @click="toggle(a.name)"><i class="dot" /><span>{{ short(a.name) }}</span></button>
    </div>
  </div>
</template>

<style scoped>
.who { position: relative; flex: none; }
.pick { display: flex; align-items: center; gap: 2px; height: 40px; padding: 0 8px 0 14px; border-radius: 20px; color: var(--mute); }
.pick:hover, .pick[aria-expanded="true"] { background: var(--soft); color: var(--fg); }
.pick > span { max-width: 170px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.menu { position: absolute; z-index: 20; right: 0; width: 280px; overflow: auto; padding: 8px; border: 1px solid var(--line); border-radius: 16px; background: var(--bg); }
.menu button { display: flex; align-items: baseline; gap: 12px; width: 100%; padding: 9px 10px; border-radius: 10px; text-align: left; line-height: 1.4; }
.menu button:hover { background: var(--soft); }
.menu span { min-width: 0; overflow-wrap: anywhere; }
.menu .small { display: block; }
.menu > p { padding: 12px 10px 4px; }
.menu .dot { border-color: var(--off); }
[aria-checked="true"] .dot { background: var(--fg); border-color: var(--fg); }
.more { padding-left: 30px !important; }
@media (max-width: 720px) { .pick > span { max-width: 84px; } }
</style>

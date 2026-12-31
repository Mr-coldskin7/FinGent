<script setup lang="ts">
/** 改一个审查角色的 skill：查什么、怎么判断、能用哪些工具。只影响审查，不影响它在别处的用法。 */
import { computed, nextTick, onMounted, reactive, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import { draftSkill, forgetSkill, rank, reads, saveSkill, tools, wire, type Skill } from '../../utils/review';

const props = defineProps<{ skill: Skill; kinds: [string, string][]; locked?: boolean; readonly?: boolean }>();
const emit = defineEmits<{ close: [] }>();
const form = reactive<Skill>({ ...props.skill, covers: [...props.skill.covers], tools: [...props.skill.tools] });
const isNew = !props.skill.name;
const want = ref('');
const busy = ref('');
const error = ref('');
const dialog = ref<HTMLDialogElement>();
const role = computed(() => rank(form));
const ready = computed(() => !!form.label.trim() && !!form.body.trim() && (role.value > 0 || form.covers.some((c) => !c.startsWith('-'))));

async function attempt(name: string, work: () => Promise<unknown>, close = true) {
  busy.value = name;
  error.value = '';
  try {
    await work();
    if (close) dialog.value?.close();
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = '';
  }
}
const draft = () => attempt('draft', async () => {
  const { label, description, body } = await draftSkill(want.value.trim());
  Object.assign(form, { label: isNew || !form.label ? label : form.label, description, body });
}, false);
const swap = (list: string[], id: string) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]);
onMounted(async () => {
  await nextTick();
  dialog.value?.showModal();
});
</script>

<template>
  <dialog ref="dialog" :aria-label="tx('审查角色')" @close="emit('close')" @click.self="dialog?.close()">
    <div v-if="readonly" class="body">
      <header class="flex"><h2>{{ tr(skill.label) }}</h2><button type="button" class="quiet push" @click="dialog?.close()">{{ tx('关闭') }}</button></header>
      <p>{{ tr(skill.description) }}</p>
      <p v-if="!role" class="small mute">{{ tx('负责查') }} {{ kinds.filter(([id]) => reads(form, id)).map(([, name]) => name).join(tx('、')) }}</p>
      <p class="small mute">{{ tx('审查要求（SKILL.md）') }}</p>
      <p class="raw">{{ skill.body }}</p>
    </div>
    <form v-else class="body" @submit.prevent="attempt('save', () => saveSkill(form))">
      <header class="flex"><h2>{{ isNew ? tx('新的审查角色') : tr(skill.label) }}</h2><button type="button" class="quiet push" @click="dialog?.close()">{{ tx('关闭') }}</button></header>
      <div class="draft">
        <input v-model="want" class="field" maxlength="500" :placeholder="tx('用一句话说要查什么，例如：查供应商最近有没有诉讼')" :aria-label="tx('要查什么')" @keydown.enter.prevent="want.trim().length > 1 && !busy && draft()" />
        <button type="button" class="btn" :disabled="!!busy || want.trim().length < 2" @click="draft">{{ busy === 'draft' ? tx('正在写') : tx('让 Agent 写草稿') }}</button>
      </div>
      <label class="small mute">{{ tx('角色名字') }}<input v-model="form.label" class="field" maxlength="20" required /></label>
      <label class="small mute">{{ tx('一句话说明') }}<input v-model="form.description" class="field" maxlength="300" /></label>
      <fieldset v-if="!role"><legend class="small mute">{{ tx('负责查') }}</legend>
        <button v-for="[id, name] in kinds" :key="id" type="button" class="chip" :aria-pressed="reads(form, id)" @click="form.covers = wire(form, id, !reads(form, id))">{{ name }}</button>
      </fieldset>
      <p v-else class="small mute">{{ role === 1 ? tx('它读前面角色的意见，不直接查信息源。') : tx('每件事都查完后，它读全部结果，只运行一次。') }}</p>
      <label class="small mute">{{ tx('审查要求（SKILL.md）') }}<textarea v-model="form.body" class="field" rows="11" maxlength="8000" spellcheck="false" required /></label>
      <p class="small mute">{{ tx('输出格式和安全要求由程序加上，改这里不会弄坏。') }}</p>
      <details v-if="role < 2"><summary class="small">{{ tx('可以用的工具，{0} 个', form.tools.length) }}</summary>
        <div class="flex tools"><button v-for="t in tools" :key="t.name" type="button" class="chip small" :aria-pressed="form.tools.includes(t.name)" :disabled="!form.tools.includes(t.name) && form.tools.length >= 8" @click="form.tools = swap(form.tools, t.name)">{{ tr(t.label) }}</button></div>
      </details>
      <p v-if="error" class="fault" role="alert">{{ error }}</p>
      <div class="flex">
        <button type="submit" class="btn main" :disabled="!!busy || locked || !ready">{{ busy === 'save' ? tx('正在保存') : tx('保存') }}</button>
        <label class="tick small"><input v-model="form.enabled" type="checkbox" />{{ tx('参加审查') }}</label>
        <button v-if="skill.changed" type="button" class="quiet small push" :disabled="!!busy || locked" @click="attempt('forget', () => forgetSkill(skill.name))">{{ tx('恢复默认') }}</button>
        <button v-else-if="!isNew && !skill.builtin" type="button" class="quiet small push" :disabled="!!busy || locked" @click="attempt('forget', () => forgetSkill(skill.name))">{{ tx('删除') }}</button>
      </div>
      <p v-if="locked" class="small mute">{{ tx('审查进行中，结束后才能修改。') }}</p>
    </form>
  </dialog>
</template>

<style scoped>
.raw { white-space: pre-wrap; overflow-wrap: anywhere; }
dialog { width: min(720px, calc(100% - 32px)); max-height: 90dvh; margin: auto; overflow: auto; padding: 0; border: 1px solid var(--line); border-radius: 18px; background: var(--bg); color: var(--fg); }
dialog::backdrop { background: rgba(0, 0, 0, 0.6); }
.body { display: flex; flex-direction: column; gap: 14px; padding: 26px; }
.draft { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px; }
label .field { display: block; width: 100%; margin-top: 4px; color: var(--fg); }
textarea { line-height: 1.6; resize: vertical; }
fieldset, .tools { display: flex; flex-wrap: wrap; gap: 8px; border: 0; }
fieldset { align-items: center; }
legend { float: left; }
summary { cursor: pointer; }
.tools { margin-top: 10px; }
.chip { padding: 3px 13px; border: 1px solid var(--off); border-radius: 16px; color: var(--mute); }
.chip:hover { border-color: var(--fg); }
.chip[aria-pressed='true'] { background: var(--fg); border-color: var(--fg); color: var(--bg); }
@media (max-width: 560px) { .draft { grid-template-columns: 1fr; } .body { padding: 20px; } }
</style>

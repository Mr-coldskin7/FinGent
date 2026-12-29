<script setup lang="ts">
/** 直接编辑内置角色的 SKILL.md（身份、分析协议、输出格式）。后端保存前会备份原文件。 */
import { tx } from '../../utils/i18n';
import { ref } from 'vue';
import { call } from '../../utils/studio';
import { friendlyError } from '../../utils/errors';

const props = defineProps<{ name: string }>();
const content = ref('');
const original = ref('');
const busy = ref(false);
const note = ref('');
const bad = ref(false);
const loaded = ref(false);

async function attempt(work: () => Promise<string>) {
  busy.value = true;
  try {
    note.value = await work();
    bad.value = false;
  } catch (e) {
    note.value = friendlyError(e);
    bad.value = true;
  } finally {
    busy.value = false;
  }
}
type Reply = { success: boolean; content?: string; message?: string; error?: string };
async function fetchFile() {
  const r = await call<Reply>(`/agents/${props.name}`);
  if (!r.success) throw new Error(r.error || tx('读取失败'));
  content.value = original.value = r.content ?? '';
  loaded.value = true;
  return '';
}
const open = (e: Event) => {
  if ((e.target as HTMLDetailsElement).open && !loaded.value) void attempt(fetchFile);
};
const save = () =>
  attempt(async () => {
    const r = await call<Reply>(`/agents/${props.name}`, 'PUT', { content: content.value });
    if (!r.success) throw new Error(r.error || tx('保存失败'));
    original.value = content.value;
    return r.message || tx('已保存，新对话生效');
  });
const reload = () =>
  attempt(async () => {
    const r = await call<Reply>('/agents/reload', 'POST');
    if (!r.success) throw new Error(r.error || tx('重新读取失败'));
    await fetchFile();
    return tx('已从磁盘重新读取');
  });
</script>

<template>
  <details class="fold" @toggle="open">
    <summary>{{ tx('高级：直接修改分析方式') }}</summary>
    <p class="small mute">{{ tx('这里是内置角色的 SKILL.md 原文，包括投票格式。改错格式会让角色投不了票，保存时会自动备份。') }}</p>
    <template v-if="loaded">
    <textarea v-model="content" class="field" rows="14" spellcheck="false" aria-label="SKILL.md" :disabled="busy" />
    <div class="flex">
      <button type="button" class="btn slim" :disabled="busy || content === original" @click="save">{{ tx('保存原文') }}</button>
      <button type="button" class="quiet small" :disabled="busy || content !== original" @click="reload">{{ tx('从磁盘重新读取') }}</button>
    </div>
    </template>
    <p v-if="note" :class="bad ? 'fault' : 'small mute'" role="status">{{ note }}</p>
  </details>
</template>

<style scoped>
.fold { border-top: 1px solid var(--line); }
textarea { width: 100%; margin: 10px 0; font: 12px/1.6 ui-monospace, Menlo, monospace; }
</style>

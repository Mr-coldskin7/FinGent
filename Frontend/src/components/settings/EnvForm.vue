<script setup lang="ts">
/** 一组 .env 选项。只提交改过的项；密钥只能写入，读不回来。 */
import { tx } from '../../utils/i18n';
import { computed, reactive, ref, watch } from 'vue';
import { agentLabel } from '../../utils/agents';
import { setApiToken } from '../../utils/api';
import { FIELD_TEXT, type EnvField } from '../../utils/envFields';
import { friendlyError } from '../../utils/errors';
import { call } from '../../utils/studio';

const props = defineProps<{
  group: string;
  fields: EnvField[];
  presets: Record<string, { base_url: string; model_name: string }>;
  roles: string[];
}>();
const emit = defineEmits<{ saved: [fields: EnvField[], restart: string[]] }>();

const form = reactive<Record<string, string>>({});
/** 要清空的密钥 */
const clearing = reactive<Record<string, boolean>>({});
const busy = ref<'' | 'save' | 'test'>('');
const note = ref<{ ok: boolean; text: string } | null>(null);

watch(
  () => props.fields,
  (list) => {
    for (const f of list) {
      form[f.key] = f.value ?? '';
      clearing[f.key] = false;
    }
  },
  { immediate: true },
);

const changed = (f: EnvField) => clearing[f.key] || String(form[f.key] ?? '') !== (f.value ?? '');
const dirty = computed(() => props.fields.filter(changed));
const isPanel = (f: EnvField) => f.key.endsWith('_PANEL');
const names = (key: string) => (form[key] ?? '').split(',').filter(Boolean);
function toggle(key: string, name: string) {
  const now = names(key);
  form[key] = (now.includes(name) ? now.filter((n) => n !== name) : [...now, name]).join(',');
}

// ── 模型组 ──
const isModel = computed(() => props.group === 'model');
/** 服务商由接口地址反推，不会和实际配置对不上 */
const preset = computed({
  get: () => Object.keys(props.presets).find((k) => props.presets[k]!.base_url === form.MODEL_BASE_URL) ?? '',
  set: (name) => {
    const p = props.presets[name];
    form.MODEL_BASE_URL = p?.base_url ?? '';
    if (p) form.MODEL_NAME = p.model_name;
  },
});
const needsKey = computed(
  () => isModel.value && !form.QIANWEN_API_KEY && form.MODEL_BASE_URL !== props.fields.find((f) => f.key === 'MODEL_BASE_URL')?.value,
);

function placeholder(f: EnvField): string {
  if (f.kind !== 'secret') return f.default ?? '';
  if (clearing[f.key]) return tx('保存后清除');
  if (f.key === 'QIANWEN_API_KEY' && needsKey.value) return tx('换了服务商，请填它的 Key');
  return f.set ? tx('已填写，留空则不变') : tx('没有填写');
}

async function attempt(kind: 'save' | 'test', work: () => Promise<{ ok: boolean; text: string }>) {
  busy.value = kind;
  note.value = null;
  try {
    note.value = await work();
  } catch (e) {
    note.value = { ok: false, text: friendlyError(e) };
  } finally {
    busy.value = '';
  }
}
const save = () =>
  attempt('save', async () => {
    const values = Object.fromEntries(dirty.value.map((f) => [f.key, clearing[f.key] ? null : String(form[f.key])]));
    const r = await call<{ fields: EnvField[]; restart: string[] }>('/settings', 'PUT', { values });
    // 令牌马上生效：这个浏览器要跟着换，否则下一次请求就被拒绝
    if ('FINGENT_API_TOKEN' in values) setApiToken(values.FINGENT_API_TOKEN ?? '');
    emit('saved', r.fields, r.restart);
    return { ok: true, text: r.restart.length ? tx('已保存，重启后端后生效') : tx('已保存，马上生效') };
  });
const test = () =>
  attempt('test', async () => {
    const r = await call<{ success: boolean; error?: string }>('/model/test', 'POST', {
      api_key: form.QIANWEN_API_KEY, base_url: form.MODEL_BASE_URL, model_name: form.MODEL_NAME,
    });
    return { ok: r.success, text: r.success ? tx('连接正常') : r.error || tx('连接失败') };
  });
</script>

<template>
  <form @submit.prevent="save">
    <label v-if="isModel" class="row">{{ tx('服务商') }}
      <select v-model="preset" class="field">
        <option v-for="(_, name) in presets" :key="name" :value="name">{{ name }}</option>
        <option value="">{{ tx('自定义') }}</option>
      </select>
    </label>

    <div v-for="f in fields" :key="f.key" class="row" :data-key="f.key">
      <label v-if="f.kind === 'bool'" class="tick"><input v-model="form[f.key]" type="checkbox" true-value="true" false-value="false" />{{ tx(FIELD_TEXT[f.key]?.[0] ?? f.key) }}</label>
      <template v-else>
        <span class="flex">
          <label :for="f.key">{{ tx(FIELD_TEXT[f.key]?.[0] ?? f.key) }}</label>
          <button v-if="f.kind === 'secret' && f.set && f.key !== 'QIANWEN_API_KEY'" type="button" class="quiet small push" @click="clearing[f.key] = !clearing[f.key]; form[f.key] = ''">{{ clearing[f.key] ? tx('不清除') : tx('清除') }}</button>
          <button v-else-if="f.kind !== 'secret' && f.default !== form[f.key]" type="button" class="quiet small push" @click="form[f.key] = f.default ?? ''">{{ tx('恢复默认') }}</button>
        </span>
        <div v-if="isPanel(f)" class="seg">
          <label v-for="n in roles" :key="n"><input type="checkbox" :checked="names(f.key).includes(n)" @change="toggle(f.key, n)" />{{ agentLabel(n) }}</label>
        </div>
        <select v-else-if="f.kind === 'select'" :id="f.key" v-model="form[f.key]" class="field"><option v-for="o in f.options" :key="o" :value="o">{{ o }}</option></select>
        <input
          v-else :id="f.key" v-model="form[f.key]" class="field" spellcheck="false" autocomplete="off"
          :type="f.kind === 'secret' ? 'password' : f.kind === 'date' ? 'date' : f.kind === 'number' || f.kind === 'int' ? 'number' : 'text'"
          :step="f.kind === 'number' ? 'any' : undefined" :min="f.min" :max="f.max" :placeholder="placeholder(f)"
        />
      </template>
      <p v-if="FIELD_TEXT[f.key]?.[1] || f.restart" class="small mute">{{ [tx(FIELD_TEXT[f.key]?.[1] ?? ''), f.restart ? tx('重启后端后生效') : ''].filter(Boolean).join(tx('。')) }}</p>
    </div>

    <div class="flex">
      <button type="submit" class="btn main" :disabled="!!busy || !dirty.length || needsKey">{{ busy === 'save' ? tx('保存中') : tx('保存') }}</button>
      <button v-if="isModel" type="button" class="btn" :disabled="!!busy || needsKey || !form.MODEL_NAME" @click="test">{{ busy === 'test' ? tx('测试中') : tx('测试连接') }}</button>
      <span v-if="dirty.length" class="small mute">{{ tx('改了 {0} 项，还没保存', dirty.length) }}</span>
    </div>
    <p v-if="note" :class="note.ok ? 'mute' : 'fault'" role="status">{{ note.text }}</p>
    <p class="small mute">{{ tx('保存到后端的 .env 文件。密钥只能写入，页面上读不出来。') }}</p>
  </form>
</template>

<style scoped>
form { display: flex; flex-direction: column; gap: 20px; }
.row { display: flex; flex-direction: column; gap: 6px; }
.row > :is(input, select) { width: 100%; }
.tick { padding: 0; }
</style>

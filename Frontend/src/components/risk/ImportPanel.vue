<script setup lang="ts">
/** 从本地导入表格：选文件 → 先检查 → 确认后才保存。 */
import { computed, onMounted, ref } from 'vue';
import { API_BASE, apiFetch } from '../../utils/api';
import { friendlyError, httpError } from '../../utils/errors';
import { tx } from '../../utils/i18n';
import { call } from '../../utils/studio';

type Kind = 'transactions' | 'payments' | 'companies' | 'holdings';
interface Summary {
  kind: Kind; count: number; skipped: number; errors: { line: number; text: string }[]; ignored_columns: string[];
  columns: { name: string; title: string }[]; sample: Record<string, unknown>[]; new_alerts?: number; not_found?: string[];
}
interface Saved { id: string; kind: Kind; filename: string; created_at: string; count: number }

const props = defineProps<{ kind: Kind }>();
const emit = defineEmits<{ changed: [] }>();
const NAMES: Record<Kind, string> = { transactions: '银行流水', payments: '付款指令', companies: '监测公司', holdings: '持仓' };

const files = ref<Saved[]>([]);
const file = ref<File | null>(null);
const seen = ref<Summary | null>(null);
const busy = ref(false);
const over = ref(false);
const error = ref('');
const notice = ref('');
const input = ref<HTMLInputElement>();
/** 金额统一折算成港元后保存，示例里的列名要对得上 */
const FIELDS: Record<string, string> = { amount: 'amount_hkd' };
const cell = (row: Record<string, unknown>, name: string) => String(row[name] ?? row[FIELDS[name] ?? ''] ?? '');
const mine = computed(() => files.value.filter((f) => f.kind === props.kind));

async function attempt(work: () => Promise<void>) {
  busy.value = true;
  error.value = '';
  try {
    await work();
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}
async function send(path: string): Promise<Summary> {
  const query = new URLSearchParams({ filename: file.value!.name, kind: props.kind });
  const res = await apiFetch(`${API_BASE}/api/v1/imports${path}?${query}`, { method: 'POST', body: file.value });
  const body = await res.json().catch(() => null);
  if (!res.ok || !body) throw httpError(res.status, body?.detail);
  return body as Summary;
}
const load = async () => { files.value = (await call<{ files: Saved[] }>('/imports')).files; };
const choose = (picked?: File | null) => attempt(async () => {
  over.value = false;
  notice.value = '';
  seen.value = null;
  file.value = picked ?? null;
  if (input.value) input.value.value = '';
  if (picked) seen.value = await send('/preview');
});
const save = () => attempt(async () => {
  const done = await send('');
  file.value = seen.value = null;
  notice.value = tx('已导入 {0} 行。', done.count)
    + (done.new_alerts ? tx('发现 {0} 条新预警。', done.new_alerts) : '')
    + (done.not_found?.length ? tx('没有找到：{0}', done.not_found.join(tx('、'))) : '');
  await load();
  emit('changed');
  if (props.kind === 'companies') await check();
});
const check = async () => {
  notice.value = tx('正在检查这些公司的新闻、公告和财报');
  const { new_alerts, failed } = await call<{ new_alerts: number; failed: string[] }>('/imports/companies/check', 'POST');
  notice.value = tx('检查完成，{0} 条新预警。', new_alerts) + (failed.length ? tx('{0} 个来源没有取到数据。', failed.length) : '');
  emit('changed');
};
const remove = (f: Saved) => attempt(async () => {
  await call(`/imports/${f.id}`, 'DELETE');
  notice.value = tx('已删除 {0}', f.filename);
  await load();
  emit('changed');
});
const template = () => attempt(async () => {
  const res = await apiFetch(`${API_BASE}/api/v1/imports/template/${props.kind}`);
  if (!res.ok) throw httpError(res.status);
  const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(await res.blob()), download: `fingent-${props.kind}.csv` });
  link.click();
  URL.revokeObjectURL(link.href);
});
onMounted(() => attempt(load));
/** Columns that have a value in the sample. The currency is gone once amounts are converted. */
const shown = computed(() => seen.value?.columns.filter((c) => seen.value!.sample.some((r) => cell(r, c.name) !== '')) ?? []);
</script>

<template>
  <section class="import">
    <div class="flex"><h3>{{ tx('导入{0}', tx(NAMES[kind])) }}</h3><button type="button" class="quiet small push" :disabled="busy" @click="template">{{ tx('下载模板') }}</button></div>
    <label class="drop" :class="{ over }" @dragover.prevent="over = true" @dragleave="over = false" @drop.prevent="choose($event.dataTransfer?.files[0])">
      <input ref="input" type="file" accept=".xlsx,.csv" :disabled="busy" @change="choose(($event.target as HTMLInputElement).files?.[0])" />
      <span>{{ file ? file.name : tx('选择或拖入 Excel、CSV 文件') }}</span>
      <span class="small mute">{{ tx('第一行是列名，最多 5000 行') }}</span>
    </label>
    <p v-if="busy" class="small mute" role="status"><i class="dot run" /> {{ notice || tx('正在读取') }}</p>
    <p v-else-if="notice" class="small" role="status">{{ notice }}</p>
    <p v-if="error" class="fault" role="alert">{{ error }}</p>
    <template v-if="seen">
      <p>{{ tx('可以导入 {0} 行', seen.count) }}<template v-if="seen.skipped">{{ tx('，{0} 行有问题会跳过', seen.skipped) }}</template></p>
      <ul v-if="seen.errors.length" class="small"><li v-for="e in seen.errors" :key="e.line">{{ tx('第 {0} 行', e.line) }} <span class="mute">{{ e.text }}</span></li></ul>
      <p v-if="seen.ignored_columns.length" class="small mute">{{ tx('没有用到的列：{0}', seen.ignored_columns.join(tx('、'))) }}</p>
      <div class="wide"><table class="small">
        <thead><tr><th v-for="c in shown" :key="c.name">{{ tx(c.title) }}</th></tr></thead>
        <tbody><tr v-for="(r, i) in seen.sample" :key="i"><td v-for="c in shown" :key="c.name">{{ cell(r, c.name) }}</td></tr></tbody>
      </table></div>
      <p v-if="kind === 'payments'" class="small mute">{{ tx('金额已折算成港元。') }}</p>
      <div class="flex"><button type="button" class="btn main" :disabled="busy" @click="save">{{ tx('确认导入') }}</button><button type="button" class="quiet small" @click="choose()">{{ tx('取消') }}</button></div>
    </template>
    <ul v-if="mine.length" class="files">
      <li v-for="f in mine" :key="f.id" class="flex"><span class="grow">{{ f.filename }} <span class="small mute">{{ tx('{0} 行', f.count) }}{{ tx('，') }}{{ f.created_at.slice(5, 16).replace('T', ' ') }}</span></span><button type="button" class="quiet small" :disabled="busy" :aria-label="tx('删除 {0}', f.filename)" @click="remove(f)">{{ tx('删除') }}</button></li>
    </ul>
    <button v-if="kind === 'companies' && mine.length" type="button" class="btn slim" :disabled="busy" @click="attempt(check)">{{ tx('立即检查') }}</button>
    <p v-if="kind !== 'holdings'" class="small mute">{{ tx('只有你的账号能看到。会诊用到时，相关的行会发给你配置的模型。') }}</p>
  </section>
</template>

<style scoped>
.import { display: flex; flex-direction: column; gap: 12px; }
.drop { display: flex; flex-direction: column; align-items: center; gap: 4px; padding: 22px 16px; border: 1.5px dashed var(--off); border-radius: 16px; text-align: center; cursor: pointer; overflow-wrap: anywhere; }
.drop:hover, .drop.over, .drop:focus-within { border-color: var(--fg); }
.drop input { position: absolute; width: 1px; height: 1px; opacity: 0; }
ul { list-style: none; }
.files li { flex-wrap: nowrap; padding: 8px 0; border-bottom: 1px solid var(--line); }
.grow { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.wide { overflow-x: auto; }
table { border-collapse: collapse; white-space: nowrap; }
th, td { padding: 6px 14px 6px 0; border-bottom: 1px solid var(--line); text-align: left; font-weight: 400; }
th { color: var(--mute); }
.btn { align-self: flex-start; }
</style>

<script setup lang="ts">
/** Every saved run on the left, its steps on the right. Saving can be switched off here. */
import { computed, onMounted, ref, watch } from 'vue';
import { friendlyError } from '../../utils/errors';
import { localTime } from '../../utils/history';
import { tr, tx } from '../../utils/i18n';
import { mineError, prefer, prefs } from '../../utils/mine';
import { STATUS, duration, getRun, listRuns, openedRun, removeAllRuns, removeRun, type Run, type RunSummary } from '../../utils/runs';
import AgentAvatar from '../studio/AgentAvatar.vue';
import RunDetail from './RunDetail.vue';

const props = defineProps<{ userId: string }>();
const emit = defineEmits<{ chat: [id: string]; alert: [id: string] }>();

const SOURCES: Record<string, string> = { '': '全部', chat: '对话', risk: '风险会诊' };
const runs = ref<RunSummary[]>([]);
const source = ref('');
const run = ref<Run | null>(null);
const chosen = ref('');
const loading = ref(true);
const error = ref('');
const clearing = ref(false);
const shown = computed(() => runs.value.filter((r) => !source.value || r.source === source.value));
const saving = computed(() => prefs.value?.save_runs ?? true);

async function open(id: string) {
  chosen.value = id;
  error.value = '';
  try {
    const got = await getRun(id, props.userId);
    if (chosen.value === id) run.value = got;
  } catch (e) {
    if (chosen.value !== id) return;
    run.value = null;
    error.value = friendlyError(e);
  }
}
async function load() {
  try {
    runs.value = await listRuns(props.userId);
    error.value = '';
  } catch (e) {
    error.value = friendlyError(e);
  }
  loading.value = false;
}
async function remove(work: () => Promise<unknown>) {
  error.value = '';
  try {
    await work();
    run.value = null;
    chosen.value = '';
    await load();
  } catch (e) {
    error.value = friendlyError(e);
  }
  clearing.value = false;
}
watch(openedRun, (id) => {
  if (!id) return;
  openedRun.value = '';
  void open(id);
}, { immediate: true });
onMounted(async () => {
  await load();
  if (!chosen.value && runs.value[0] && matchMedia('(min-width: 901px)').matches) void open(runs.value[0].id);
});
</script>

<template>
  <div class="pad">
    <div class="flex top">
      <label class="tick"><input type="checkbox" :checked="saving" data-test="save-runs" @change="prefer({ save_runs: ($event.target as HTMLInputElement).checked })" />{{ tx('保存每次运行的过程') }}</label>
      <span class="small mute">{{ saving ? tx('存进数据库，重启后还在。保留最近 200 次。') : tx('已关闭，新的运行不会留下记录。已有的还在。') }}</span>
      <template v-if="runs.length">
        <button v-if="!clearing" type="button" class="quiet small push" @click="clearing = true">{{ tx('全部删除') }}</button>
        <button v-else type="button" class="quiet small push" @click="remove(() => removeAllRuns(userId))" @blur="clearing = false">{{ tx('确定删除全部记录') }}</button>
      </template>
    </div>
    <p v-if="error || mineError" class="fault" role="alert">{{ error || mineError }}</p>
    <p v-if="!loading && !runs.length && !error" class="mute">{{ tx('还没有运行记录。提一个问题或做一次风险会诊，这里会保存每一步：谁在分析、查了什么数据、怎么投票。') }}</p>
    <div v-else class="split" :class="{ reading: !!run }">
      <div class="list">
        <div class="tabs" role="tablist" :aria-label="tx('运行的类型')">
          <button v-for="(name, k) in SOURCES" :key="k" type="button" role="tab" :aria-selected="source === k" @click="source = k"><i class="dot" />{{ tx(name) }}</button>
        </div>
        <button v-for="r in shown" :key="r.id" type="button" class="item" :class="{ on: r.id === chosen }" :aria-current="r.id === chosen || undefined" @click="open(r.id)">
          <span class="name">{{ tr(r.title) }}</span>
          <span class="small mute">{{ [localTime(r.created_at), duration(r.ms), r.status !== 'done' && tx(STATUS[r.status])].filter(Boolean).join(tx('，')) }}</span>
          <span v-if="r.agents.length" class="faces"><AgentAvatar v-for="a in r.agents.slice(0, 6)" :key="a.name" :name="a.name" :size="24" /></span>
        </button>
        <p v-if="!shown.length && !loading" class="small mute">{{ tx('没有这一类记录。') }}</p>
      </div>
      <div v-if="run" class="detail">
        <button type="button" class="quiet back" @click="run = null; chosen = ''">← {{ tx('返回') }}</button>
        <RunDetail :key="run.id" :run="run" @chat="emit('chat', $event)" @alert="emit('alert', $event)" @remove="remove(() => removeRun(run!.id, userId))" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.top { gap: 8px 18px; padding-bottom: 14px; border-bottom: 1px solid var(--line); margin-bottom: 18px; }
.split { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 40px; align-items: start; }
.list { display: flex; flex-direction: column; }
.list .tabs { gap: 16px; margin-bottom: 6px; font-size: 14px; }
.item { display: flex; flex-direction: column; gap: 3px; padding: 11px 12px; border-radius: 12px; text-align: left; }
.item:hover, .item.on { background: var(--soft); }
.name { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; overflow-wrap: anywhere; }
.faces { display: flex; gap: 2px; margin-top: 3px; }
.back { display: none; }
@media (max-width: 900px) {
  .split { grid-template-columns: minmax(0, 1fr); }
  .reading .list { display: none; }
  .back { display: inline-block; margin-bottom: 14px; }
}
</style>

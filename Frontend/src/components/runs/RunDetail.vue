<script setup lang="ts">
/** One run: who worked when, and every step. Can be played back step by step. */
import { computed, onBeforeUnmount, ref } from 'vue';
import { agentLabel } from '../../utils/agents';
import { voteLabel } from '../../utils/chat';
import { tr, tx } from '../../utils/i18n';
import { STATUS, clock, duration, type Run } from '../../utils/runs';
import AgentAvatar from '../studio/AgentAvatar.vue';

const props = defineProps<{ run: Run }>();
const emit = defineEmits<{ chat: [id: string]; alert: [id: string]; remove: [] }>();

const only = ref<string | null>(null);
const steps = computed(() => props.run.steps.map((s, i) => ({ ...s, i })));
const shown = computed(() => steps.value.filter((s) => only.value === null || s.agent === only.value));
const total = computed(() => Math.max(props.run.ms, 1));
const at = (ms: number) => `${Math.min(100, (ms / total.value) * 100)}%`;
/** Lanes: the system itself, then the roles in the order they started */
const lanes = computed(() => [
  { name: '', start_ms: 0, end_ms: props.run.ms, vote: undefined, failed: false },
  ...props.run.agents.map((a) => ({ ...a, end_ms: a.end_ms ?? props.run.ms })),
]);
const marks = (name: string) => steps.value.filter((s) => s.agent === name);
const label = (name: string) => (name ? agentLabel(name) : tx('系统'));

// ── playback ──
const last = computed(() => steps.value.length - 1);
const cursor = ref(last.value);
const playing = ref(false);
const nowMs = computed(() => (cursor.value >= last.value ? props.run.ms : steps.value[cursor.value]?.t_ms ?? 0));
let timer: ReturnType<typeof setInterval> | undefined;
function pause() {
  clearInterval(timer);
  playing.value = false;
}
function play() {
  if (playing.value) return pause();
  if (cursor.value >= last.value) cursor.value = 0;
  playing.value = true;
  timer = setInterval(() => {
    if (cursor.value >= last.value) pause();
    else cursor.value += 1;
  }, 600);
}
onBeforeUnmount(pause);
const confirming = ref(false);
</script>

<template>
  <article>
    <h2>{{ tr(run.title) }}</h2>
    <p class="mute">{{ [tx(STATUS[run.status]), duration(run.ms), run.agents.length && tx('{0} 个角色', run.agents.length), run.tools && tx('取数 {0} 次', run.tools)].filter(Boolean).join(tx('，')) }}</p>
    <p v-if="run.status !== 'done' && run.result" class="fault">{{ tr(run.result) }}</p>
    <div class="flex small acts">
      <button v-if="run.thread_id" type="button" class="btn slim" @click="emit('chat', run.thread_id)">{{ tx('打开对话') }}</button>
      <button v-if="run.alert_id" type="button" class="btn slim" @click="emit('alert', run.alert_id)">{{ tx('打开预警') }}</button>
      <button v-if="!confirming" type="button" class="quiet push" @click="confirming = true">{{ tx('删除') }}</button>
      <button v-else type="button" class="quiet push" @click="emit('remove')" @blur="confirming = false">{{ tx('确认删除') }}</button>
    </div>

    <section class="lanes" :aria-label="tx('谁在什么时候工作')">
      <button v-for="l in lanes" :key="l.name" type="button" class="lane" :class="{ off: only !== null && only !== l.name }" :aria-pressed="only === l.name" @click="only = only === l.name ? null : l.name">
        <span class="who"><AgentAvatar :name="l.name" :size="30" /><span>{{ label(l.name) }}</span></span>
        <span class="track">
          <span v-if="l.name" class="bar" :class="{ failed: l.failed }" :style="{ left: at(l.start_ms), width: at(l.end_ms - l.start_ms) }" />
          <i v-for="s in marks(l.name)" :key="s.i" class="dot" :class="s.i <= cursor ? 'on' : 'off'" :style="{ left: at(s.t_ms) }" :title="tr(s.title)" />
          <span class="head" :style="{ left: at(nowMs) }" />
        </span>
        <span class="small vote">{{ l.failed ? tx('未完成') : l.vote && l.end_ms <= nowMs ? voteLabel(l.vote) : '' }}</span>
      </button>
    </section>

    <div v-if="steps.length > 1" class="flex player">
      <button type="button" class="btn slim" data-test="play" @click="play">{{ playing ? tx('暂停') : tx('逐步回放') }}</button>
      <input v-model.number="cursor" type="range" min="0" :max="last" :aria-label="tx('看到第几步')" @input="pause" />
      <span class="small mute num">{{ tx('第 {0} / {1} 步', cursor + 1, steps.length) }}<template v-if="nowMs">{{ tx('，') }}{{ clock(nowMs) }}</template></span>
    </div>

    <p v-if="only !== null" class="small mute">{{ tx('只看{0}的步骤', label(only)) }} <button type="button" class="quiet" @click="only = null">{{ tx('显示全部') }}</button></p>
    <ol>
      <li v-for="s in shown" :key="s.i" :class="{ later: s.i > cursor, now: playing && s.i === cursor }" data-test="step">
        <span class="small mute num when">{{ clock(s.t_ms) }}</span>
        <i class="dot" :class="s.failed ? 'bad' : s.i <= cursor ? 'on' : 'off'" />
        <div class="what">
          <p><span class="mute">{{ label(s.agent) }}{{ tx('，') }}</span><strong>{{ tr(s.title) }}</strong><span v-if="s.vote">{{ tx('：') }}{{ voteLabel(s.vote) }}</span><span v-if="s.failed" class="fault">{{ tx('，失败') }}</span><span v-if="s.ms" class="small mute took">{{ duration(s.ms) }}</span></p>
          <details v-if="s.kind === 'tool' || s.kind === 'thought'">
            <summary class="small mute">{{ s.kind === 'tool' ? tx('查了什么，得到什么') : tx('看思考内容') }}</summary>
            <pre v-if="s.input">{{ s.input }}</pre>
            <pre v-if="s.text">{{ s.text }}</pre>
          </details>
          <p v-else-if="s.text" class="mute">{{ tr(s.text) }}</p>
        </div>
      </li>
    </ol>
    <p v-if="!steps.length" class="mute">{{ tx('这次没有记录到步骤。') }}</p>
  </article>
</template>

<style scoped>
h2 { overflow-wrap: anywhere; }
.acts { margin: 14px 0 26px; }
.lanes { display: flex; flex-direction: column; border-top: 1px solid var(--line); }
.lane { display: grid; grid-template-columns: 150px minmax(0, 1fr) 64px; align-items: center; gap: 14px; padding: 8px 0; border-bottom: 1px solid var(--line); text-align: left; }
.lane.off { opacity: 0.4; }
.who { display: flex; align-items: center; gap: 10px; min-width: 0; font-size: 14px; }
.who > :last-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.lane:hover .who { text-decoration: underline; text-underline-offset: 4px; }
.track { position: relative; height: 26px; margin: 0 5px; }
.bar { position: absolute; top: 4px; height: 18px; min-width: 4px; border-radius: 9px; background: var(--soft); border: 1px solid var(--line); }
.bar.failed { border-style: dashed; }
.track .dot { position: absolute; top: 9px; width: 8px; height: 8px; margin-left: -4px; background: var(--bg); }
.track .dot.on { background: var(--fg); }
.head { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--blue-dot); }
.vote { text-align: right; }
.player { margin: 20px 0 8px; flex-wrap: nowrap; }
.player input { flex: 1; min-width: 60px; }
.player span { white-space: nowrap; }
ol { list-style: none; margin-top: 18px; }
li { position: relative; display: grid; grid-template-columns: 40px 9px minmax(0, 1fr); gap: 14px; padding-bottom: 18px; transition: opacity 0.2s; }
li.later { opacity: 0.35; }
li .dot { margin-top: 8px; }
li .dot.bad { border-style: dashed; }
li:not(:last-child)::before { content: ""; position: absolute; left: 58px; top: 22px; bottom: -4px; border-left: 2px dotted var(--off); }
.when, .player .num { font-size: 14px; }
.when { padding-top: 3px; text-align: right; }
.what { overflow-wrap: anywhere; }
.now .what { background: var(--soft); border-radius: 10px; box-shadow: 0 0 0 8px var(--soft); }
strong { font-weight: 600; }
.took { margin-left: 10px; }
summary { cursor: pointer; padding: 3px 0; }
pre { margin-top: 6px; max-height: 240px; overflow: auto; padding: 10px 12px; border-radius: 10px; background: var(--soft); font: 12px/1.6 ui-monospace, Menlo, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
@media (max-width: 720px) {
  .lane { grid-template-columns: 34px minmax(0, 1fr) 52px; gap: 8px; }
  .who > :last-child { display: none; }
  .player { flex-wrap: wrap; }
}
</style>

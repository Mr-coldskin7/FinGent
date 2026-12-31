<script setup lang="ts">
/** 首页「今天发生了什么」放哪些内容，逐项选。 */
import { computed, onMounted, ref } from 'vue';
import { tr, tx } from '../../utils/i18n';
import { mineError, prefer, prefs, type Preferences } from '../../utils/mine';
import { macroNumbers, type MacroNumber } from '../../utils/news';
import NewsKinds from '../NewsKinds.vue';

const emit = defineEmits<{ close: []; changed: []; topics: [] }>();
const numbers = ref<MacroNumber[]>([]);
const p = computed(() => prefs.value!);
async function set(change: Partial<Preferences>) {
  if (await prefer(change)) emit('changed');
}
const flip = (id: string) =>
  set({ home_indicators: p.value.home_indicators.includes(id) ? p.value.home_indicators.filter((x) => x !== id) : [...p.value.home_indicators, id] });
onMounted(() => macroNumbers().then((n) => { numbers.value = n; }, () => {}));
</script>

<template>
  <div v-if="prefs" class="box">
    <div class="flex"><strong>{{ tx('首页显示什么') }}</strong><button type="button" class="quiet small push" @click="emit('close')">{{ tx('完成') }}</button></div>
    <div>
      <p class="small mute">{{ tx('新闻') }}</p>
      <NewsKinds :chosen="p.home_news" :label="tx('首页的新闻种类')" @change="set({ home_news: $event })" />
      <button type="button" class="quiet small topics" @click="emit('topics')">{{ tx('管理关注的主题') }}</button>
    </div>
    <div>
      <p class="small mute">{{ tx('提醒') }}</p>
      <div class="pills small">
        <button type="button" class="pill" :aria-pressed="p.home_alerts" @click="set({ home_alerts: !p.home_alerts })">{{ tx('风险预警') }}</button>
        <button type="button" class="pill" :aria-pressed="p.home_release" @click="set({ home_release: !p.home_release })">{{ tx('下一个重要数据') }}</button>
      </div>
    </div>
    <div v-if="numbers.length">
      <p class="small mute">{{ tx('宏观指标') }}</p>
      <div class="pills small"><button v-for="n in numbers" :key="n.id" type="button" class="pill" :aria-pressed="p.home_indicators.includes(n.id)" @click="flip(n.id)">{{ tr(n.name) }}</button></div>
    </div>
    <p v-if="mineError" class="fault small" role="alert">{{ mineError }}</p>
  </div>
</template>

<style scoped>
.box { display: flex; flex-direction: column; gap: 14px; margin: 12px 0; padding: 18px 20px; border: 1px solid var(--line); border-radius: 14px; }
p { margin-bottom: 6px; }
.topics { margin-top: 8px; }
.pills { display: flex; flex-wrap: wrap; gap: 8px; }
.pill { padding: 4px 12px; border: 1px solid var(--line); border-radius: 999px; color: var(--mute); }
.pill:hover { border-color: var(--fg); }
.pill[aria-pressed="true"] { background: var(--fg); border-color: var(--fg); color: var(--bg); }
</style>

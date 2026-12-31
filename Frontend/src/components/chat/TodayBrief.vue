<script setup lang="ts">
/** 首页的「今天」：待确认的预警、重要新闻、下一个数据。每一块各取各的，取不到就不显示。 */
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import { tr, tx } from '../../utils/i18n';
import { prefs } from '../../utils/mine';
import { followNews, macroNumbers, newsTime, upcoming, whyText, type MacroNumber, type News, type Release } from '../../utils/news';
import { askPush, connected, loadChannels } from '../../utils/push';
import HomeSettings from './HomeSettings.vue';
import { liveAlerts, opened, plainTitle, type Alert } from '../../utils/risk';

const emit = defineEmits<{ go: [to: 'news' | 'macro' | 'risk' | 'topics'] }>();
const news = ref<News[]>([]);
const total = ref(0);
const alerts = ref<Alert[]>([]);
const pending = ref(0);
const next = ref<Release>();
const numbers = ref<MacroNumber[]>([]);
const editing = ref(false);
/** 预警和新闻一共最多几条 */
const ROWS = 3;
/** 按用户选的顺序 */
const chosen = computed(() => (prefs.value?.home_indicators ?? []).flatMap((id) => numbers.value.filter((n) => n.id === id && n.value !== null)));
const showAlerts = computed(() => prefs.value?.home_alerts !== false && pending.value > 0);
const urgent = computed(() => (showAlerts.value ? alerts.value : []));
const showNext = computed(() => prefs.value?.home_release !== false && !!next.value);

const feed = followNews(() => ({ important: true }), (p) => {
  news.value = p.items;
  total.value = p.total;
}, () => {});
function openAlert(a: Alert) {
  opened.value = a.alert_id;
  emit('go', 'risk');
}
watch(() => prefs.value?.home_indicators.length, (n) => {
  if (n && !numbers.value.length) macroNumbers().then((all) => { numbers.value = all; }, () => {});
}, { immediate: true });
onMounted(() => {
  void loadChannels();
  void feed.load();
  liveAlerts.list({ category: '', risk_level: 'HIGH', status: 'pending' }).then((l) => {
    pending.value = l.counts.pending;
    alerts.value = l.alerts.filter((a) => !a.is_simulated).slice(0, 1);
  }, () => {});
  upcoming().then((r) => { next.value = r[0]; }, () => {});
});
onUnmounted(feed.stop);
</script>

<template>
  <section class="today" :aria-label="tx('今天发生了什么')">
    <div class="flex head">
      <h2>{{ tx('今天发生了什么') }}</h2>
      <span class="flex push small">
        <button v-if="total" type="button" class="quiet" @click="emit('go', 'news')">{{ tx('全部 {0} 条新闻', total) }}</button>
        <button v-if="prefs" type="button" class="quiet" :aria-expanded="editing" @click="editing = !editing">{{ tx('自定义') }}</button>
      </span>
    </div>
    <HomeSettings v-if="editing" @close="editing = false" @changed="feed.load()" @topics="emit('go', 'topics')" />
    <div v-if="chosen.length" class="numbers">
      <button v-for="n in chosen" :key="n.id" type="button" @click="emit('go', 'macro')"><span class="small mute">{{ tr(n.name) }}</span><span class="num">{{ n.value!.toFixed(2) }}{{ tr(n.unit) }}</span></button>
    </div>
    <ul>
      <li v-for="a in urgent" :key="a.alert_id"><span class="small mute">{{ tx('高风险') }}</span><button type="button" class="line" @click="openAlert(a)">{{ tr(plainTitle(a)) }}</button></li>
      <li v-for="n in news.slice(0, ROWS - urgent.length)" :key="n.id">
        <span class="small mute">{{ newsTime(n.published_at) }}</span>
        <a v-if="n.url" class="line" :href="n.url" target="_blank" rel="noopener noreferrer">{{ n.title }}</a><span v-else class="line">{{ n.title }}</span>
        <span v-if="n.starred" class="small" :title="tx('已收藏')" aria-hidden="true">★</span>
        <span class="small mute why">{{ whyText(n) }}</span>
      </li>
    </ul>
    <div class="flex small foot">
      <button v-if="showAlerts" type="button" class="quiet" @click="emit('go', 'risk')">{{ tx('{0} 条预警待确认', pending) }}</button>
      <button v-if="showNext && next" type="button" class="quiet" @click="emit('go', 'macro')">{{ tr(next.title) }}{{ tx('，') }}{{ tr(next.countdown_label) }}</button>
      <button v-if="connected?.length === 0" type="button" class="quiet" @click="askPush = true">{{ tx('连接推送，有消息发到手机') }}</button>
    </div>
  </section>
</template>

<style scoped>
.today { width: 100%; max-width: 808px; margin: 0 auto; padding: 26px 24px 0; font-size: 13px; }
.today .small { font-size: 12px; }
.head { padding-bottom: 4px; border-bottom: 1px solid var(--line); }
h2 { font-size: 14px; }
li { list-style: none; display: flex; align-items: baseline; gap: 12px; padding: 5px 0; border-bottom: 1px solid var(--line); }
li > .small:first-child { flex: none; width: 74px; font-variant-numeric: tabular-nums; }
.line { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-decoration: none; }
.line:hover { text-decoration: underline; }
.why { flex: none; max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.numbers { display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 4px 20px; padding: 6px 0; border-bottom: 1px solid var(--line); }
.numbers span { display: block; }
.foot { gap: 6px 22px; margin-top: 6px; }
@media (max-width: 720px) {
  .today { padding: 4px 16px 24px; }
  li { flex-wrap: wrap; gap: 0 12px; }
  li > .small:first-child { width: auto; }
  .line { order: 3; flex: 0 0 100%; white-space: normal; }
}
</style>

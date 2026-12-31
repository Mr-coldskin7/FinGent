<script setup lang="ts">
/** 所有来源的新闻按时间排在一起，可以按主题、来源、重要程度筛选。 */
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import { follow, topics as followed, unfollow } from '../../utils/mine';
import { followNews, newsTopic, upcoming, type News, type Release } from '../../utils/news';
import NewsPush from './NewsPush.vue';
import NewsRow from './NewsRow.vue';

const emit = defineEmits<{ consult: [event: Record<string, unknown>, title: string]; macro: [] }>();
const TOPICS = ['利率', '通胀', '就业', '流动性', '贸易'];
const STEP = 50;

const items = ref<News[]>([]);
const failed = ref<string[]>([]);
const updating = ref(true);
const updatedAt = ref('');
const error = ref('');
const kind = ref<'key' | 'risk' | 'all'>('key');
const source = ref('');
const search = ref('');
const count = ref(STEP);
const pushing = ref(false);
const next = ref<Release>();

const feed = followNews(() => ({ hours: 24 }), (p) => {
  items.value = p.items;
  failed.value = p.failed;
  updating.value = p.updating;
  updatedAt.value = p.updated_at;
  error.value = '';
}, (e) => {
  error.value = friendlyError(e);
  updating.value = false;
});
const sources = computed(() => [...new Set(items.value.map((n) => n.source))]);
const word = computed(() => search.value.trim().toLowerCase());
const shown = computed(() => items.value.filter((n) =>
  // 搜索和选主题时在全部新闻里找
  (kind.value === 'all' || (kind.value === 'risk' ? n.risk : !!n.why || !!word.value || !!newsTopic.value))
  && (!newsTopic.value || n.topics.includes(newsTopic.value) || n.follows.includes(newsTopic.value))
  && (!source.value || n.source === source.value)
  && (!word.value || `${n.title} ${n.summary} ${n.symbols.join(' ')}`.toLowerCase().includes(word.value))));
const chips = computed(() => [...followed.value, ...TOPICS.filter((t) => !followed.value.includes(t))]);
const canFollow = computed(() => word.value.length > 1 && word.value.length <= 30 && !followed.value.some((t) => t.toLowerCase() === word.value));
watch([kind, source, search, newsTopic], () => { count.value = STEP; });

function refresh() {
  updating.value = true;
  void feed.load(true);
}
async function followSearch() {
  if (await follow(search.value.trim())) refresh();
}
async function drop(topic: string) {
  await unfollow(topic);
  newsTopic.value = '';
  void feed.load();
}
onMounted(() => {
  void feed.load();
  upcoming().then((r) => { next.value = r[0]; }, () => {});
});
onUnmounted(feed.stop);
</script>

<template>
  <div>
    <button v-if="next" type="button" class="next small" @click="emit('macro')">
      <span class="mute">{{ tx('下一个重要数据') }}</span> {{ tr(next.title) }} <span class="mute">{{ next.release_time_bj.slice(5, 16).replace('T', ' ') }}{{ tx('，') }}{{ tr(next.countdown_label) }}</span>
    </button>
    <div class="flex bar">
      <div class="tabs" role="tablist" :aria-label="tx('重要程度')">
        <button v-for="[id, name] in ([['key', '重要'], ['risk', '风险'], ['all', '全部']] as const)" :key="id" type="button" role="tab" :aria-selected="kind === id" @click="kind = id"><i class="dot" />{{ tx(name) }}</button>
      </div>
      <span class="flex push">
        <input v-model="search" type="search" class="field find" maxlength="40" :placeholder="tx('搜新闻')" :aria-label="tx('搜新闻')" />
        <select v-model="source" class="field" :aria-label="tx('按来源筛选')"><option value="">{{ tx('全部来源') }}</option><option v-for="s in sources" :key="s" :value="s">{{ tx(s) }}</option></select>
      </span>
    </div>
    <div class="flex chips small" role="group" :aria-label="tx('关注的主题')">
      <button v-for="t in chips" :key="t" type="button" :aria-pressed="newsTopic === t" @click="newsTopic = newsTopic === t ? '' : t">{{ tx(t) }}</button>
      <button v-if="newsTopic && followed.includes(newsTopic)" type="button" class="quiet plain" @click="drop(newsTopic)">{{ tx('不再关注“{0}”', newsTopic) }}</button>
      <button v-else-if="newsTopic" type="button" class="quiet plain" @click="follow(newsTopic)">{{ tx('关注“{0}”', newsTopic) }}</button>
      <button v-else-if="canFollow" type="button" class="quiet plain" @click="followSearch">{{ tx('关注“{0}”', search.trim()) }}</button>
    </div>
    <div class="flex small mute state">
      <span v-if="updating" class="flex" role="status"><i class="dot run" />{{ tx('正在取新消息') }}</span>
      <span v-else-if="updatedAt">{{ tx('{0} 更新', updatedAt.slice(11, 16)) }}{{ tx('，最近 24 小时共 {0} 条', items.length) }}</span>
      <span v-if="failed.length && !updating">{{ tx('暂时没取全：{0}', failed.map((f) => tx(f)).join(tx('、'))) }}</span>
      <span class="flex push">
        <button type="button" class="quiet" :aria-expanded="pushing" @click="pushing = !pushing">{{ tx('推送设置') }}</button>
        <button type="button" class="btn slim" :disabled="updating" @click="refresh">{{ tx('刷新') }}</button>
      </span>
    </div>
    <NewsPush v-if="pushing" />
    <p v-if="error" class="fault" role="alert">{{ error }}</p>
    <ul v-if="shown.length">
      <NewsRow v-for="n in shown.slice(0, count)" :key="n.id" :news="n" @consult="(e, t) => emit('consult', e, t)" />
    </ul>
    <p v-else-if="!updating && !error" class="mute empty">{{ tx('没有符合条件的新闻。') }}</p>
    <button v-if="shown.length > count" type="button" class="btn more" @click="count += STEP">{{ tx('再看一些') }}</button>
  </div>
</template>

<style scoped>
.next { display: block; width: 100%; padding: 10px 16px; border-radius: 12px; background: var(--soft); }
.bar { margin-top: 12px; }
.field { height: 36px; }
.find { width: 180px; }
.chips { gap: 8px; margin-top: 10px; }
.chips button:not(.plain) { padding: 4px 12px; border: 1px solid var(--line); border-radius: 999px; }
.chips button:hover { border-color: var(--fg); }
.chips [aria-pressed="true"] { background: var(--fg); border-color: var(--fg); color: var(--bg); }
.state { margin-top: 12px; }
.fault, .empty, .more { margin-top: 18px; }
ul { margin-top: 6px; }
@media (max-width: 720px) { .bar .push { margin-left: 0; width: 100%; } .find { flex: 1; } }
</style>

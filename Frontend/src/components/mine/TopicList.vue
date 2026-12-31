<script setup lang="ts">
/** 关注的主题，例如非农：下一次公布的时间，和提到它的新闻。 */
import { computed, onMounted, onUnmounted, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import { follow, topics, unfollow } from '../../utils/mine';
import { followNews, upcoming, type News, type Release } from '../../utils/news';
import NewsRow from '../market/NewsRow.vue';

const emit = defineEmits<{ consult: [event: Record<string, unknown>, title: string]; macro: [] }>();
const IDEAS = ['非农', 'CPI', '加息', '关税', '黄金', '原油', '半导体'];
const word = ref('');
const only = ref('');
const items = ref<News[]>([]);
const releases = ref<Release[]>([]);
const updating = ref(true);
const error = ref('');
const feed = followNews(() => ({ hours: 168, followed: true, limit: 300 }), (p) => {
  items.value = p.items;
  updating.value = p.updating;
  error.value = '';
}, (e) => {
  error.value = friendlyError(e);
  updating.value = false;
});
const ideas = computed(() => IDEAS.filter((i) => !topics.value.includes(i)));
const shown = computed(() => items.value.filter((n) => !only.value || n.follows.includes(only.value)));
const nextOf = (t: string) => releases.value.find((r) => r.title.toLowerCase().includes(t.toLowerCase()));

async function add(text: string) {
  if (!text.trim() || !(await follow(text.trim()))) return;
  word.value = '';
  void feed.load();
}
async function drop(t: string) {
  await unfollow(t);
  if (only.value === t) only.value = '';
  void feed.load();
}
onMounted(() => {
  void feed.load();
  upcoming().then((r) => { releases.value = r; }, () => {});
});
onUnmounted(feed.stop);
</script>

<template>
  <div>
    <form class="flex" @submit.prevent="add(word)">
      <input v-model="word" class="field" maxlength="30" :placeholder="tx('例如：非农、加息、黄金')" :aria-label="tx('要关注的主题')" />
      <button type="submit" class="btn main" :disabled="word.trim().length < 2">{{ tx('关注') }}</button>
      <button v-for="i in ideas" :key="i" type="button" class="quiet small" @click="add(i)">{{ tx(i) }}</button>
    </form>
    <p class="small mute lead">{{ tx('提到这些主题的新闻会出现在这里和首页，打开新闻推送后也会推给你。') }}</p>
    <div v-if="topics.length" class="cards">
      <article v-for="t in topics" :key="t" :class="{ on: only === t }">
        <button type="button" class="pick" :aria-pressed="only === t" @click="only = only === t ? '' : t"><strong>{{ tx(t) }}</strong><span class="small mute">{{ tx('一周内 {0} 条新闻', items.filter((n) => n.follows.includes(t)).length) }}</span></button>
        <button v-if="nextOf(t)" type="button" class="quiet small" @click="emit('macro')">{{ tx('{0} 公布', nextOf(t)!.release_time_bj.slice(5, 16).replace('T', ' ')) }}{{ tx('，') }}{{ tr(nextOf(t)!.countdown_label) }}</button>
        <button type="button" class="drop mute" :aria-label="tx('不再关注“{0}”', t)" @click="drop(t)">×</button>
      </article>
    </div>
    <p v-if="error" class="fault" role="alert">{{ error }}</p>
    <ul v-if="shown.length"><NewsRow v-for="n in shown" :key="n.id" :news="n" @consult="(e, t) => emit('consult', e, t)" /></ul>
    <p v-else-if="updating" class="flex mute lead" role="status"><i class="dot run" />{{ tx('正在取新消息') }}</p>
    <p v-else-if="topics.length && !error" class="mute lead">{{ tx('还没有提到这些主题的新闻。') }}</p>
  </div>
</template>

<style scoped>
.lead, .fault { margin-top: 12px; }
.field { width: 260px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px; margin: 16px 0 8px; }
article { position: relative; padding: 12px 36px 12px 16px; border: 1px solid var(--line); border-radius: 14px; }
article.on { border-color: var(--fg); }
.pick span { display: block; }
.drop { position: absolute; top: 6px; right: 6px; width: 30px; height: 30px; text-align: center; }
.drop:hover { color: var(--fg); }
</style>

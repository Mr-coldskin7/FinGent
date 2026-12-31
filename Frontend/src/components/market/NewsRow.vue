<script setup lang="ts">
/** 一条新闻：时间、标题、为什么重要，以及收藏和会诊。 */
import { ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tx } from '../../utils/i18n';
import { newsEvent, newsTime, whyText, type News } from '../../utils/news';
import StarButton from '../StarButton.vue';

const props = defineProps<{ news: News }>();
const emit = defineEmits<{ consult: [event: Record<string, unknown>, title: string] }>();
const busy = ref(false);
const error = ref('');
async function consult() {
  busy.value = true;
  error.value = '';
  try {
    emit('consult', await newsEvent(props.news.id), props.news.title);
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <li>
    <time class="small mute">{{ newsTime(news.published_at) }}</time>
    <div class="grow">
      <a v-if="news.url" :href="news.url" target="_blank" rel="noopener noreferrer" :class="{ key: news.why }">{{ news.title }}</a>
      <span v-else :class="{ key: news.why }">{{ news.title }}</span>
      <span class="small mute meta"><b v-if="news.why">{{ whyText(news) }}</b><b v-if="news.risk">{{ tx('风险') }}</b><span>{{ tx(news.source) }}</span></span>
      <span v-if="error" class="small fault" role="alert">{{ error }}</span>
    </div>
    <StarButton :item="{ kind: 'news', key: news.id, title: news.title.slice(0, 400), source: news.source.slice(0, 100), url: news.url, at: news.published_at }" />
    <button type="button" class="btn slim" :disabled="busy" :aria-label="tx('对这条消息发起会诊：{0}', news.title)" @click="consult">{{ tx('会诊') }}</button>
  </li>
</template>

<style scoped>
li { list-style: none; display: flex; align-items: center; gap: 10px; padding: 11px 0; border-bottom: 1px solid var(--line); }
time { flex: none; width: 84px; align-self: flex-start; padding-top: 2px; font-variant-numeric: tabular-nums; }
.grow { flex: 1; min-width: 0; overflow-wrap: anywhere; }
a { text-decoration: none; }
a:hover { text-decoration: underline; }
.key { font-weight: 600; }
.meta { display: flex; flex-wrap: wrap; gap: 0 12px; }
.meta b { color: var(--fg); font-weight: 400; }
.fault { display: block; margin-top: 4px; }
@media (max-width: 720px) {
  li { flex-wrap: wrap; gap: 2px 8px; }
  time { width: 100%; padding: 0; }
}
</style>

<script setup lang="ts">
/** 新闻推送：关闭、有重要的就发、每天一次。发之前可以先看内容。 */
import { onMounted, ref } from 'vue';
import { friendlyError } from '../../utils/errors';
import { tr, tx } from '../../utils/i18n';
import NewsKinds from '../NewsKinds.vue';
import PushHint from '../PushHint.vue';
import type { PushState } from '../../utils/news';
import { prefer, prefs } from '../../utils/mine';
import { call } from '../../utils/studio';

const MODES = [
  ['off', '不推送', ''],
  ['instant', '有重要新闻就推', '最多每半小时一条，几条新闻合成一条消息；23 点到 7 点不打扰'],
  ['daily', '每天推一次', '过去 24 小时最重要的 10 条'],
] as const;
const STATUS: Record<string, string> = { sending: '正在发送', sent: '已发送', failed: '没有发出去', dry_run: '没有配置渠道，只记录了内容' };
const state = ref<PushState>();
const preview = ref<{ title: string; text: string; count: number }>();
const error = ref('');
const busy = ref(false);

async function run(job: () => Promise<unknown>) {
  busy.value = true;
  error.value = '';
  try {
    await job();
  } catch (e) {
    error.value = friendlyError(e);
  } finally {
    busy.value = false;
  }
}
const load = () => run(async () => { state.value = await call<PushState>('/news/push'); });
const save = (mode: PushState['mode'], hour: number) =>
  run(async () => { state.value = await call<PushState>('/news/push', 'PUT', { mode, hour }); });
const look = () => run(async () => { preview.value = await call('/news/push/preview', 'POST'); });
const send = () => run(async () => {
  state.value = await call<PushState>('/news/push/send', 'POST');
  preview.value = undefined;
});
async function pick(push_news: string[]) {
  await prefer({ push_news });
  if (preview.value) await look();
}
onMounted(load);
</script>

<template>
  <section class="push-box">
    <template v-if="state">
      <fieldset class="modes" :disabled="busy">
        <label v-for="[id, name, about] in MODES" :key="id" class="tick">
          <input type="radio" name="news-push" :value="id" :checked="state.mode === id" @change="save(id, state.hour)" />
          <span>{{ tx(name) }}<span v-if="about" class="small mute about">{{ tx(about) }}</span></span>
          <select v-if="id === 'daily'" class="field" :value="state.hour" :aria-label="tx('每天几点推送')" @change="save('daily', +($event.target as HTMLSelectElement).value)">
            <option v-for="h in 24" :key="h" :value="h - 1">{{ String(h - 1).padStart(2, '0') }}:00</option>
          </select>
        </label>
      </fieldset>
      <div v-if="prefs">
        <p class="small mute kinds">{{ tx('推哪些新闻') }}</p>
        <NewsKinds :chosen="prefs.push_news" :without="['starred']" :label="tx('推哪些新闻')" @change="pick" />
      </div>
      <p class="small mute">
        {{ tx('后端开着的时候才会推送。') }}
      </p>
      <PushHint />
      <p v-for="l in state.log.slice(0, 3)" :key="l.slot" class="small mute">{{ l.at.slice(5, 16).replace('T', ' ') }} {{ tx(STATUS[l.status] ?? l.status) }}{{ tx('，') }}{{ tx('{0} 条新闻', l.items.length) }}<template v-if="l.error">{{ tx('，') }}{{ tr(l.error) }}</template></p>
      <div class="flex">
        <button type="button" class="btn slim" :disabled="busy" @click="look">{{ tx('看看会发什么') }}</button>
      </div>
      <div v-if="preview" class="preview">
        <template v-if="preview.count">
          <strong>{{ tr(preview.title) }}</strong>
          <pre class="small">{{ preview.text }}</pre>
          <button v-if="state.channels.length" type="button" class="btn slim main" :disabled="busy" @click="send">{{ tx('现在就发这一条') }}</button>
        </template>
        <p v-else class="mute">{{ tx('最近 24 小时没有重要新闻。') }}</p>
      </div>
    </template>
    <p v-if="error" class="fault" role="alert">{{ error }} <button v-if="!state" type="button" class="quiet" @click="load">{{ tx('重试') }}</button></p>
  </section>
</template>

<style scoped>
.push-box { display: flex; flex-direction: column; gap: 10px; margin-top: 16px; padding: 18px 20px; border: 1px solid var(--line); border-radius: 14px; }
.modes { border: 0; }
.kinds { margin-bottom: 6px; }
.about { display: block; }
.tick .field { height: 34px; margin-left: auto; }
.preview { padding-top: 12px; border-top: 1px solid var(--line); }
pre { margin: 8px 0 12px; font-family: inherit; white-space: pre-wrap; overflow-wrap: anywhere; }
</style>

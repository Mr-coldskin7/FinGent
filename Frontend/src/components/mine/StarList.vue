<script setup lang="ts">
/** 加了星标的新闻、宏观数据、日程和预警。 */
import { computed, onMounted, ref } from 'vue';
import { tr, tx } from '../../utils/i18n';
import { stars, type Saved, type StarKind } from '../../utils/mine';
import { macroNumbers, type MacroNumber } from '../../utils/news';
import StarButton from '../StarButton.vue';

const emit = defineEmits<{ alert: [id: string]; macro: [] }>();
const KINDS: Record<StarKind, string> = { news: '新闻', indicator: '宏观数据', release: '数据日程', alert: '预警' };
const kind = ref<StarKind | ''>('');
const present = computed(() => (Object.keys(KINDS) as StarKind[]).filter((k) => stars.value.some((s) => s.kind === k)));
const shown = computed(() => stars.value.filter((s) => !kind.value || !present.value.includes(kind.value) || s.kind === kind.value));
/** 收藏的宏观数据显示现在的数值，不是收藏那一刻的 */
const numbers = ref<MacroNumber[]>([]);
const now = (s: Saved) => (s.kind === 'indicator' ? numbers.value.find((n) => n.id === s.key && n.value !== null) : undefined);
const change = (n: MacroNumber) => (n.change ? tx('较前值 {0}', `${n.change > 0 ? '+' : '−'}${+Math.abs(n.change).toFixed(4)}`) : tx('与前值相同'));
onMounted(() => {
  if (stars.value.some((s) => s.kind === 'indicator')) macroNumbers().then((all) => { numbers.value = all; }, () => {});
});
const open = (s: Saved) => (s.kind === 'alert' ? emit('alert', s.key) : emit('macro'));
</script>

<template>
  <div>
    <div v-if="present.length > 1" class="tabs" role="tablist" :aria-label="tx('收藏的类型')">
      <button type="button" role="tab" :aria-selected="!kind" @click="kind = ''"><i class="dot" />{{ tx('全部') }}</button>
      <button v-for="k in present" :key="k" type="button" role="tab" :aria-selected="kind === k" @click="kind = k"><i class="dot" />{{ tx(KINDS[k]) }}</button>
    </div>
    <ul v-if="shown.length">
      <li v-for="s in shown" :key="s.kind + s.key">
        <div class="grow">
          <a v-if="s.kind === 'news' && s.url" :href="s.url" target="_blank" rel="noopener noreferrer">{{ s.title }}</a>
          <span v-else-if="s.kind === 'news'">{{ s.title }}</span>
          <button v-else type="button" class="open" @click="open(s)">{{ tr(s.title) }}</button>
          <span class="small mute meta">{{ [tx(KINDS[s.kind]), s.source && tx(s.source), (now(s)?.as_of ?? s.at)?.slice(0, 16).replace('T', ' ')].filter(Boolean).join(tx('，')) }}</span>
        </div>
        <span v-if="now(s)" class="value"><span class="num">{{ +now(s)!.value!.toFixed(4) }}{{ tr(now(s)!.unit) }}</span><span class="small mute">{{ now(s)!.change === null ? '' : change(now(s)!) }}</span></span>
        <StarButton :item="{ kind: s.kind, key: s.key, title: s.title }" />
      </li>
    </ul>
    <p v-else class="mute">{{ tx('还没有收藏。在新闻、宏观数据或预警旁边点星标，就会放到这里。') }}</p>
  </div>
</template>

<style scoped>
li { list-style: none; display: flex; align-items: center; gap: 12px; padding: 12px 0; border-bottom: 1px solid var(--line); }
.grow { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.meta { display: block; }
.value { flex: none; text-align: right; }
.value > span { display: block; }
a { text-decoration: none; }
a:hover, .open:hover { text-decoration: underline; }
</style>

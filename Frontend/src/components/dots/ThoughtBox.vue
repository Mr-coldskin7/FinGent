<script setup lang="ts">
/** 模型推理原文，边想边出；多个角色时可切换。没有推理内容的模型不显示。 */
import { computed, nextTick, ref, watch } from 'vue';
import { agentLabel } from '../../utils/agents';
import { tx } from '../../utils/i18n';

const props = defineProps<{ thoughts: Record<string, string>; running?: boolean }>();
const names = computed(() => Object.keys(props.thoughts));
/** 没有手动选时，显示最近在想的那个 */
const chosen = ref<string | null>(null);
const latest = ref('');
watch(
  () => names.value.map((n) => props.thoughts[n]!.length),
  (now, before) => {
    const i = now.findIndex((len, k) => len !== before?.[k]);
    if (i >= 0) latest.value = names.value[i]!;
  },
  { immediate: true },
);
const who = computed(() => chosen.value ?? latest.value);
const text = computed(() => (props.thoughts[who.value] ?? '').trimEnd());
const box = ref<HTMLElement>();

/** 跟到最新，除非用户在往上翻 */
watch(text, async () => {
  const el = box.value;
  const following = !el || el.scrollHeight - el.scrollTop - el.clientHeight < 40;
  await nextTick();
  if (props.running && following) box.value?.scrollTo?.({ top: box.value.scrollHeight });
});
</script>

<template>
  <details v-if="names.length" class="thoughts" :open="running">
    <summary class="small" :class="{ mute: !running }">{{ tx('模型的思考过程') }}</summary>
    <div v-if="names.length > 1" class="tabs small" role="tablist">
      <button v-for="n in names" :key="n" type="button" role="tab" :aria-selected="n === who" @click="chosen = n"><i class="dot" />{{ agentLabel(n) || tx('理解问题') }}</button>
    </div>
    <div ref="box" class="text small mute" tabindex="0">{{ text }}</div>
  </details>
</template>

<style scoped>
.thoughts { margin-top: 14px; }
summary { cursor: pointer; }
.tabs { flex-wrap: wrap; gap: 0 18px; }
.text { margin-top: 8px; max-height: 220px; overflow: auto; padding: 12px 16px; border: 1px solid var(--line); border-radius: 14px; white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.7; }
</style>

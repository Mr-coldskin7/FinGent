<script setup lang="ts">
import { tx } from '../utils/i18n';
import { nextTick, ref, watch } from 'vue';

const text = defineModel<string>({ required: true });
const props = defineProps<{ loading: boolean; placeholder: string }>();
const emit = defineEmits<{ send: []; stop: [] }>();
const box = ref<HTMLTextAreaElement>();

watch(text, async () => {
  await nextTick();
  if (!box.value) return;
  box.value.style.height = 'auto';
  box.value.style.height = `${Math.min(box.value.scrollHeight, 140)}px`;
});
const send = () => {
  if (!props.loading && text.value.trim()) emit('send');
};
/** 输入法选词时的回车不能当成发送 */
const onEnter = (e: KeyboardEvent) => {
  if (e.shiftKey || e.isComposing) return;
  e.preventDefault();
  send();
};
defineExpose({ focus: () => box.value?.focus() });
</script>

<template>
  <form class="askbar" @submit.prevent="send">
    <textarea ref="box" v-model="text" rows="1" :aria-label="tx('提问')" :placeholder="placeholder" @keydown.enter="onEnter" />
    <slot />
    <button v-if="loading" type="button" class="btn" @click="emit('stop')">{{ tx('停止') }}</button>
    <button v-else type="submit" class="btn main" :disabled="!text.trim()">{{ tx('发送') }}</button>
  </form>
</template>

<style scoped>
textarea { padding-block: 8px; line-height: 24px; resize: none; height: 40px; }
textarea:placeholder-shown { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
</style>

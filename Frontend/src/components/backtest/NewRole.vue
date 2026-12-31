<script setup lang="ts">
/** 在回测页直接新建一个分析角色，和「Agent 编排」里用的是同一个编辑器。 */
import { onMounted, ref } from 'vue';
import { tx } from '../../utils/i18n';
import AgentEditor from '../studio/AgentEditor.vue';

const emit = defineEmits<{ saved: [name: string]; close: [] }>();
const dialog = ref<HTMLDialogElement>();
onMounted(() => dialog.value?.showModal());
</script>

<template>
  <dialog ref="dialog" :aria-label="tx('新建角色')" @close="emit('close')">
    <AgentEditor :name="null" @saved="emit('saved', $event)" @close="dialog?.close()" />
  </dialog>
</template>

<style scoped>
dialog { width: min(560px, calc(100% - 32px)); max-height: 88dvh; margin: auto; overflow: auto; border: 1px solid var(--line); border-radius: 18px; background: var(--bg); color: var(--fg); }
dialog::backdrop { background: rgba(0, 0, 0, 0.6); }
</style>

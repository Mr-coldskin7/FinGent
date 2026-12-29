<script setup lang="ts">
import { computed } from 'vue';
import { agentAvatar, agentColor, canonicalAgentKey } from '../../utils/agents';
import { defaultBot, parseBot } from '../../utils/bot';
import BotFace, { type Mood } from './BotFace.vue';

/** 传 name 用已保存的资料；编辑时用 avatar / color 覆盖，实时预览。 */
const props = withDefaults(
  defineProps<{ name?: string; avatar?: string; color?: string; size?: number; mood?: Mood }>(),
  { avatar: undefined, color: undefined, name: '', size: 36, mood: 'idle' },
);
const value = computed(() => props.avatar || agentAvatar(props.name));
const tint = computed(() => props.color || agentColor(props.name));
const isImage = computed(() => value.value.startsWith('data:image/'));
const look = computed(() => parseBot(value.value) ?? parseBot(defaultBot(canonicalAgentKey(props.name)))!);
</script>

<template>
  <span class="avatar" :class="{ photo: isImage }" aria-hidden="true" :style="{ width: size + 'px', height: size + 'px' }">
    <img v-if="isImage" :src="value" alt="" />
    <BotFace v-else :look="look" :color="tint" :mood="mood" />
  </span>
</template>

<style scoped>
.avatar { display: inline-flex; flex-shrink: 0; }
.photo { border-radius: 50%; overflow: hidden; }
img { width: 100%; height: 100%; object-fit: cover; }
</style>

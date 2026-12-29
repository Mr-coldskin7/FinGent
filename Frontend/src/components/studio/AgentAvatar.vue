<script setup lang="ts">
import { computed } from 'vue';
import { agentAvatar, canonicalAgentKey } from '../../utils/agents';
import { TEAM_BOT, defaultBot, parseBot } from '../../utils/bot';
import type { Mood } from '../../utils/dotbot';
import BotFace from './BotFace.vue';

/** 传 name 用已保存的资料；不传 name 表示整个团队；编辑时用 avatar 覆盖，实时预览。 */
const props = withDefaults(
  defineProps<{ name?: string; avatar?: string; size?: number; mood?: Mood; follow?: boolean }>(),
  { avatar: undefined, name: '', size: 40, mood: 'idle' },
);
const value = computed(() => props.avatar || agentAvatar(props.name) || (props.name ? defaultBot(canonicalAgentKey(props.name)) : TEAM_BOT));
const isImage = computed(() => value.value.startsWith('data:image/'));
const look = computed(() => parseBot(value.value) ?? parseBot(defaultBot(canonicalAgentKey(props.name)))!);
</script>

<template>
  <span class="avatar" aria-hidden="true" :style="{ width: size + 'px', height: size + 'px' }">
    <img v-if="isImage" :src="value" alt="" />
    <BotFace v-else :look="look" :mood="mood" :follow="follow" />
  </span>
</template>

<style scoped>
.avatar { display: inline-block; flex: none; max-width: 100%; }
img { display: block; width: 100%; height: 100%; object-fit: cover; border-radius: 50%; }
</style>

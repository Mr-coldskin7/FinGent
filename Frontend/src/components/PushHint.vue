<script setup lang="ts">
/** 推送会发到哪里；一个渠道都没连时，带人去设置。 */
import { computed, onMounted } from 'vue';
import { tx } from '../utils/i18n';
import { CHANNELS, askPush, connected, loadChannels } from '../utils/push';

const none = computed(() => connected.value?.length === 0);
onMounted(() => void loadChannels());
</script>

<template>
  <p v-if="connected" class="flex small hint">
    <i class="dot" :class="none ? 'off' : 'on'" />
    <span class="mute">{{ none ? tx('还没有连接推送渠道。可以用飞书、企业微信、邮箱或微信接收') : tx('推送会发到：{0}', connected.map((c) => tx(CHANNELS[c]!)).join(tx('、'))) }}</span>
    <button type="button" class="quiet" @click="askPush = true">{{ none ? tx('去连接') : tx('推送设置') }}</button>
  </p>
</template>

<style scoped>
.hint { gap: 6px 10px; }
</style>

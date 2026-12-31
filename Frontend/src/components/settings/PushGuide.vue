<script setup lang="ts">
/** 第一次连接推送时照着做的步骤。 */
import { onMounted, computed } from 'vue';
import { tx } from '../../utils/i18n';
import { CHANNELS, connected, loadChannels } from '../../utils/push';

const GUIDES: Record<string, string[]> = {
  feishu: ['在飞书群里打开「设置」，进入「群机器人」，添加「自定义机器人」', '安全设置选「自定义关键词」，填：风险预警', '复制 Webhook 地址，粘贴到下面的飞书一栏并保存', '在页面底部点「发送测试预警」，群里收到就好了'],
  wecom: ['在企业微信群里打开右上角菜单，添加「群机器人」', '复制机器人的 Webhook 地址，粘贴到下面的企业微信一栏并保存', '在页面底部点「发送测试预警」，群里收到就好了'],
  email: ['登录发件邮箱的网页版，在设置里找到 POP3/SMTP 服务并开启，得到一个授权码。Gmail 是在账号安全里创建「应用专用密码」', '在下面填写发件邮箱和授权码；要发给别人时再填收件邮箱，然后保存', '在页面底部点「发送测试预警」，收到邮件就好了。没看到时先查垃圾邮件'],
  ilink: ['在下面填写 ilink.py 的路径并保存', '在页面底部扫码登录微信，再点「开启微信绑定」', '用你的微信给机器人发一条消息，这个微信就会收到推送'],
};
const none = computed(() => connected.value?.length === 0);
onMounted(() => void loadChannels());
</script>

<template>
  <div class="guide">
    <p v-if="none"><b>{{ tx('还没有连接推送，任选一个渠道就行') }}</b></p>
    <details v-for="(steps, id) in GUIDES" :key="id" class="fold" :open="none && id === 'feishu'">
      <summary>{{ tx('怎么连接{0}', tx(CHANNELS[id]!)) }}<span v-if="connected?.includes(id)" class="small mute">{{ tx('，') }}{{ tx('已连接') }}</span></summary>
      <ol><li v-for="s in steps" :key="s">{{ tx(s) }}</li></ol>
    </details>
  </div>
</template>

<style scoped>
.guide { margin-bottom: 28px; }
ol { padding-left: 22px; line-height: 1.8; }
</style>

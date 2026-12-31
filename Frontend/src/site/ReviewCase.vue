<script setup lang="ts">
/** 官网风险指挥中心的首页：硅谷银行倒闭前夜的一次审查，界面和完整版是同一个。 */
import { nextTick, ref } from 'vue';
import ReviewBoard from '../components/risk/ReviewBoard.vue';
import { lang } from '../utils/i18n';
import type { Text } from './content';
import { SPEED, items, ofCategory, recordedAt, recordedReview, reset, shownKind, took, type CaseItem } from './review-tape';
import SourceAdder from './SourceAdder.vue';

defineProps<{ shown?: boolean }>();
const t = (text: Text) => text[lang.value === 'en' ? 1 : 0];
const list = ref<CaseItem[]>([]);
const adding = ref(false);
const board = ref<InstanceType<typeof ReviewBoard>>();
/** 换一个就从头开始 */
const round = ref(0);
const dialog = ref<HTMLDialogElement>();
const day = recordedAt.slice(0, 10);
const span: Text = [`${Math.floor(took / 60)} 分 ${took % 60} 秒`, `${Math.floor(took / 60)} min ${took % 60} s`];
const ABOUT: Text = [
  `消息都是真实的公开信息，附原文链接；基金、持仓和付款是模拟的。这是 ${day} 用真实模型录下的一次审查，原本用了 ${span[0]}，这里按 ${SPEED} 倍速播放。录制时没有给 Agent 任何工具，只给了当天早上之前的材料；模型的训练数据里可能有这件事的结局，所以它不能证明预测能力。你可以勾选信息源、拉线、改角色的要求，或导入自己的消息；改过之后会用免费额度上的开源模型现场审查，不再播放录像。改动和决定只留在这个页面。`,
  `The messages are real public information with links; the fund, its holdings and the payment are simulated. This review was recorded with a real model on ${day}. It took ${span[1]} and plays here at ${SPEED}x speed. The agents had no tools and only saw material from before that morning. The model may have learned the outcome in training, so this does not prove it can predict. You can pick sources, rewire them, change what a role checks or add your own messages; a changed review runs live on an open model with a free allowance instead of the recording. Changes and decisions stay on this page. The case itself is in Chinese.`,
];
function restore() {
  reset();
  round.value++;
}
async function show(found: CaseItem[]) {
  if (!found.length) return;
  list.value = found;
  await nextTick();
  dialog.value?.showModal();
}
</script>

<template>
  <div>
    <p>{{ t(['2023 年 3 月 10 日早上，香港。你负责一家基金的风控，手上有一笔 3,900 万港元的款正要汇进硅谷银行。最近两周还来了六条消息，有的要紧，有的无关。哪些和你有关，它们之间有没有联系？', 'Hong Kong, the morning of 10 March 2023. You run risk control for a fund, and HK$39 million is about to be sent to Silicon Valley Bank. Six other messages came in over the past two weeks; some matter, some do not. Which concern you, and are they connected?']) }}</p>
    <p class="small mute">{{ t(ABOUT) }}</p>
    <div class="desk"><ReviewBoard :key="round" ref="board" :source="recordedReview" :shown="shown" @import="adding = true" @list="show(ofCategory($event))" @open="show(items.filter((i) => i.alert_id === $event))" /></div>
    <p class="small flex under">
      <span v-if="shownKind" class="mute" role="status" data-test="kind">{{ shownKind === 'live' ? t(['上面是刚才由免费额度上的开源模型现场审查的结果，没有工具，也没有联网。', 'Above: reviewed live just now by an open model on the free allowance, without tools or web access.']) : t(['上面是录好的审查。', 'Above: the recorded review.']) }}</span>
      <button type="button" class="quiet small push" @click="restore">{{ t(['恢复原来的案例', 'Restore the original case']) }}</button>
    </p>
    <SourceAdder v-if="adding" @close="adding = false" @added="board?.load()" />
    <details class="after">
      <summary>{{ t(['后来发生了什么', 'What happened next']) }}</summary>
      <p>{{ t(['当地时间 3 月 10 日，加州监管部门关闭了硅谷银行，由美国联邦存款保险公司（FDIC）接管。有保险的存款最迟 3 月 13 日可以取用，超过保险上限的部分当时只承诺先付一部分。', 'On 10 March local time, California regulators closed Silicon Valley Bank and the FDIC took over. Insured deposits were to be available by 13 March; for the rest, only an advance payment was promised at that point.']) }} <a href="https://www.fdic.gov/news/press-releases/2023/pr23016.html" target="_blank" rel="noopener noreferrer">{{ t(['FDIC 公告', 'FDIC release']) }}</a></p>
      <p>{{ t(['3 月 12 日，美国财政部、美联储和 FDIC 宣布，所有存款人从 3 月 13 日起可以取用全部存款。', 'On 12 March, the US Treasury, the Federal Reserve and the FDIC announced that all depositors would have access to all of their money from 13 March.']) }} <a href="https://www.federalreserve.gov/newsevents/pressreleases/monetary20230312b.htm" target="_blank" rel="noopener noreferrer">{{ t(['联合声明', 'Joint statement']) }}</a></p>
    </details>
    <dialog ref="dialog" :aria-label="t(['消息原文', 'Messages'])" @click.self="dialog?.close()">
      <div class="body">
        <button type="button" class="quiet push" @click="dialog?.close()">{{ t(['关闭', 'Close']) }}</button>
        <article v-for="i in list" :key="i.alert_id">
          <h3>{{ i.title }}</h3>
          <p class="small mute">{{ i.date }} · {{ i.source }}<template v-if="i.simulated"> · {{ t(['模拟数据', 'Simulated']) }}</template></p>
          <p>{{ i.detail }}</p>
          <a v-if="i.url" :href="i.url" target="_blank" rel="noopener noreferrer">{{ t(['查看原文', 'Read the original']) }}</a>
        </article>
      </div>
    </dialog>
  </div>
</template>

<style scoped>
p + p { margin-top: 10px; }
.desk { margin-top: 20px; border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
.desk :deep(h1) { font-size: 24px; }
.under { margin-top: 12px; }
.after { margin-top: 20px; }
.after summary { cursor: pointer; }
.after p { margin-top: 10px; }
dialog { width: min(680px, calc(100% - 32px)); max-height: 86dvh; margin: auto; overflow: auto; padding: 0; border: 1px solid var(--line); border-radius: 18px; background: var(--bg); color: var(--fg); }
dialog::backdrop { background: rgba(0, 0, 0, 0.6); }
.body { display: flex; flex-direction: column; gap: 20px; padding: 26px; }
.body > button { align-self: flex-end; }
article { display: flex; flex-direction: column; gap: 6px; overflow-wrap: anywhere; }
</style>

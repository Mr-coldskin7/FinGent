<script setup lang="ts">
/** 项目官网，单页静态。文字在 content.ts，截图在 shots/，在线体验在 LiveDemo.vue。 */
import { marked } from 'marked';
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watchEffect } from 'vue';
import AgentAvatar from '../components/studio/AgentAvatar.vue';
import { lang } from '../utils/i18n';
import { theme } from '../utils/theme';
import LiveDemo from './LiveDemo.vue';
import MonitorPage from './MonitorPage.vue';
import EvalPage from './EvalPage.vue';
import ReviewEval from './ReviewEval.vue';
import RiskPage from './RiskPage.vue';
import WordMark from './WordMark.vue';
import { COMMANDS, DOCS, FEATURES, FILM, NAV, PAGES, PITCH, REPO, SKILL_SAMPLE, STEPS, TAGLINE, TEAM, TRAITS, doc, type Text } from './content';

const shots = import.meta.glob<string>('./shots/*.webp', { eager: true, query: '?url', import: 'default' });
const t = (text: Text) => text[lang.value === 'en' ? 1 : 0];
const shot = (name: string) => shots[`./shots/${name}-${lang.value}.webp`];
const copied = ref(false);
const taglineSize = (width: number) => Math.min(54, Math.max(27, width * 0.036));
/** Long pages live at #/name; every other hash is a place on the front page. */
const texts = import.meta.glob<string>('./pages/*.*.md', { eager: true, query: '?raw', import: 'default' });
const hash = ref(location.hash);
const page = computed(() => PAGES.find((p) => hash.value === `#/${p.id}`));
// Our own files, fixed at build time, so the HTML needs no cleaning.
const article = computed(() => {
  const text = (l: string) => texts[`./pages/${page.value?.id}.${l}.md`]?.trim();
  return marked.parse(text(lang.value) || text('zh') || '', { async: false });
});
async function onHash() {
  const was = page.value;
  hash.value = location.hash;
  if (!page.value && !was) return; // the browser scrolls within the front page itself
  await nextTick();
  const place = page.value ? null : document.getElementById(location.hash.slice(1));
  if (place) place.scrollIntoView({ behavior: 'instant' });
  else scrollTo({ top: 0, behavior: 'instant' });
  onScroll();
}

/** The first screen is only the name; the menu fades in with the first scroll. */
const menu = ref(false);
const onScroll = () => (menu.value = !!page.value || scrollY > innerHeight * 0.3);
onMounted(() => {
  onScroll();
  addEventListener('scroll', onScroll, { passive: true });
  addEventListener('hashchange', onHash);
});
onBeforeUnmount(() => {
  removeEventListener('scroll', onScroll);
  removeEventListener('hashchange', onHash);
});
watchEffect(() => {
  document.title = page.value ? `${t(page.value.name)} | FinGent` : t(['FinGent：盯着持仓的多 Agent 风险助手', 'FinGent: agents that watch your holdings for risk']);
});
async function copy() {
  try {
    await navigator.clipboard.writeText(COMMANDS);
    copied.value = true;
    setTimeout(() => (copied.value = false), 2000);
  } catch {
    // 浏览器不允许时，文字仍可手动选中
  }
}
</script>

<template>
  <header class="top" :class="{ shown: menu }">
    <nav :aria-label="t(['页面导航', 'Page'])"><a v-for="n in NAV" :key="n.id" :href="`#${n.id}`">{{ t(n.name) }}</a><a v-for="p in PAGES" :key="p.id" :href="`#/${p.id}`" :aria-current="page === p ? 'page' : undefined">{{ t(p.name) }}</a></nav>
    <button type="button" class="quiet" @click="lang = lang === 'en' ? 'zh' : 'en'">{{ lang === 'en' ? '中文' : 'English' }}</button>
    <button type="button" class="quiet theme" @click="theme = theme === 'dark' ? 'light' : 'dark'">{{ theme === 'dark' ? t(['白色', 'Light']) : t(['黑色', 'Dark']) }}</button>
    <a class="btn slim" :href="REPO">GitHub</a>
  </header>

  <main v-if="page" class="page" :class="{ wide: ['risk', 'monitor', 'eval'].includes(page.id) }">
    <a class="quiet" href="#top">{{ t(['回到首页', 'Back to the front page']) }}</a>
    <h1>{{ t(page.name) }}</h1>
    <p class="lead mute">{{ t(page.lead) }}</p>
    <RiskPage v-if="page.id === 'risk'" />
    <template v-else-if="page.id === 'eval'"><ReviewEval /><EvalPage /></template>
    <MonitorPage v-else-if="page.id === 'monitor'" />
    <article v-else-if="article" class="text" v-html="article" />
    <p v-else class="unwritten">{{ t(['这一页还在写。', 'This page is still being written.']) }}</p>
  </main>
  <main v-else id="top">
    <section class="hero">
      <h1><span class="hidden">FinGent</span><WordMark word="FinGent" /></h1>
      <p class="tagline"><span class="hidden">{{ t(TAGLINE) }}</span><WordMark :word="t(TAGLINE)" :size="taglineSize" /></p>
      <a class="down" href="#meet" :aria-label="t(['往下看', 'Scroll down'])"><i class="dot on" /><i class="dot on" /><i class="dot on" /></a>
    </section>

    <section id="meet" class="meet">
      <h2>{{ t(PITCH.title) }}</h2>
      <p class="lead">{{ t(PITCH.lead) }}</p>
      <div class="flex"><a class="btn main" href="#try">{{ t(['在线体验', 'Try it online']) }}</a><a class="btn" href="#/risk">{{ t(['风险指挥中心', 'Risk command centre']) }}</a><a class="btn" href="#/monitor">{{ t(['查看实时监控', 'Live monitor']) }}</a><a class="btn" :href="REPO">{{ t(['到 GitHub 看源码和文档', 'Code and docs on GitHub']) }}</a></div>
      <div class="faces"><AgentAvatar v-for="a in TEAM" :key="a.name" :name="a.name" :size="260" follow /></div>
    </section>

    <section v-if="FILM" id="film" class="band film">
      <iframe v-if="/^https:/.test(FILM.src)" :src="FILM.src" :title="t(['FinGent 宣传片', 'FinGent film'])" allow="fullscreen; encrypted-media; picture-in-picture" allowfullscreen loading="lazy" />
      <video v-else :src="FILM.src" :poster="FILM.poster" controls playsinline preload="metadata" />
      <p v-if="FILM.posts.length" class="flex"><a v-for="x in FILM.posts" :key="x.url" class="btn" :href="x.url">{{ x.name }}</a></p>
    </section>

    <section id="agents" class="band">
      <h2>{{ t(['每个角色只负责一件事', 'Each agent has one job']) }}</h2>
      <ul class="team"><li v-for="a in TEAM" :key="a.name"><AgentAvatar :name="a.name" :size="104" follow /><div><h3>{{ t(a.label) }}</h3><p>{{ t(a.does) }}</p></div></li></ul>
    </section>

    <section id="own" class="band own">
      <div>
        <h2>{{ t(['把你信任的思路，也变成一个角色', 'Turn a way of thinking you trust into an agent']) }}</h2>
        <p class="lead">{{ t(['关注的抖音或推特博主，怎么选股、怎么控制仓位？把他们公开的内容蒸馏成一份 SKILL.md，导入 FinGent，就能和其他角色一起分析、一起投票。', 'How does a blogger you follow on Douyin or X pick stocks and size positions? Distil their public posts into a SKILL.md and import it. The new agent analyses and votes with the others.']) }}</p>
        <p>{{ t(['自带的「涨停大姨」就是这样一个角色：一位虚构的短线博主，全部想法写在一份文件里。', 'The built-in Limit-up Auntie is one: a fictional short-term trading blogger, written in a single file.']) }}</p>
        <a class="btn" href="#try">{{ t(['在线试一个自己的角色', 'Try your own agent online']) }}</a>
      </div>
      <figure><pre lang="zh-CN"><code>{{ SKILL_SAMPLE }}</code></pre><AgentAvatar name="tiktok-auntie" :size="190" follow /></figure>
    </section>

    <section id="try" class="band">
      <h2>{{ t(['现在就试，不用安装', 'Try it now, nothing to install']) }}</h2>
      <p class="lead">{{ t(['真实行情，真实模型。几个角色会同时分析一只股票，再汇总分歧。这里只有价格数据；新闻、公告、辩论和回测在完整版里。', 'Real prices and a real model. Several agents analyse a stock at once, then sum up where they differ. Only price data is available here; news, filings, debate and backtests are in the full version.']) }}</p>
      <LiveDemo />
    </section>

    <section id="features" class="band">
      <h2>{{ t(['完整版还能做什么', 'What the full version adds']) }}</h2>
      <article v-for="f in FEATURES" :key="f.shot" class="feature">
        <div>
          <h3>{{ t(f.title) }}</h3>
          <p>{{ t(f.text) }}</p>
          <ul><li v-for="p in f.points" :key="p[0]"><i class="dot on" />{{ t(p) }}</li></ul>
        </div>
        <img :src="shot(f.shot)" :width="f.size[0]" :height="f.size[1]" :alt="t(['界面截图：', 'Screenshot: ']) + t(f.title)" loading="lazy" :class="f.shot" />
      </article>
      <p class="small mute">{{ t(['截图使用演示账号，策略和持仓只作示例。', 'Screenshots use a demo account. The strategy and holdings are examples.']) }}</p>
    </section>

    <section id="how" class="band">
      <h2>{{ t(['一次完整会诊的过程', 'How a full consultation works']) }}</h2>
      <ol class="steps"><li v-for="s in STEPS" :key="s.title[0]"><i class="dot on" /><h3>{{ t(s.title) }}</h3><p>{{ t(s.text) }}</p></li></ol>
      <dl class="traits"><div v-for="x in TRAITS" :key="x.title[0]"><dt>{{ t(x.title) }}</dt><dd>{{ t(x.text) }}</dd></div></dl>
    </section>

    <section id="start" class="band start">
      <div>
        <h2>{{ t(['在自己的电脑上运行', 'Run it on your computer']) }}</h2>
        <p>{{ t(['需要 Python 3.12、uv 和 Node.js 22.12 以上，以及一个大模型的 API Key。启动后打开 localhost:5173，注册账号，在设置里填写 Key。最后两行要在两个终端里分别运行。', 'You need Python 3.12, uv, Node.js 22.12 or later, and an API key for a language model. Then open localhost:5173, create an account and enter the key in Settings. Run the last two lines in separate terminals.']) }}</p>
        <ul class="docs"><li v-for="d in DOCS" :key="d.file"><a :href="doc(d.file)">{{ t(d.name) }}</a></li><li><a :href="doc(lang === 'en' ? 'README.md' : 'README.zh-CN.md')">{{ t(['完整说明', 'Full README']) }}</a></li></ul>
        <p v-if="lang === 'en'" class="small mute">The detailed documents are in Chinese.</p>
      </div>
      <div class="code"><button type="button" class="btn slim" @click="copy">{{ copied ? t(['已复制', 'Copied']) : t(['复制', 'Copy']) }}</button><pre><code>{{ COMMANDS }}</code></pre></div>
    </section>
  </main>

  <footer>
    <span class="brand">FinGent</span>
    <p class="small mute">{{ t(['供学习和研究使用，输出不构成投资建议。', 'For study and research. Its output is not investment advice.']) }}</p>
    <a v-for="p in PAGES" :key="p.id" :href="`#/${p.id}`">{{ t(p.name) }}</a><a :href="REPO">GitHub</a><a :href="`${REPO}/graphs/contributors`">{{ t(['贡献者', 'Contributors']) }}</a><a :href="`${REPO}/issues`">{{ t(['反馈问题', 'Report an issue']) }}</a>
  </footer>
</template>

<style>
/* The app keeps the window still and scrolls inside; a website scrolls as usual. */
html, body, #site { height: auto; overflow: visible; }
html { scroll-behavior: smooth; scroll-padding-top: 64px; }
body { overflow-x: clip; font-size: 16px; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
</style>
<style scoped>
.top, .hero, .meet, .band, footer { padding-inline: max(5vw, 18px); }
.top { position: fixed; inset: 0 0 auto; z-index: 2; opacity: 0; pointer-events: none; transition: opacity 0.6s; display: flex; align-items: center; gap: 22px; min-height: 64px; background: var(--bg); }
.top.shown, .top:focus-within { opacity: 1; pointer-events: auto; }
.brand { font: 400 24px/1 var(--serif); text-decoration: none; }
nav { display: flex; gap: 28px; margin-right: auto; }
nav a, footer a { text-decoration: none; }
nav a:is(:hover, [aria-current]), footer a:hover { text-decoration: underline; text-underline-offset: 6px; }
.top .quiet { min-height: 44px; white-space: nowrap; }
a.btn { text-decoration: none; }
.hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }

.hero { position: relative; display: grid; align-content: center; gap: clamp(18px, 3.4vh, 40px); height: 100svh; overflow: clip; }
.hero h1 { width: 100%; }
.down { position: absolute; left: 50%; bottom: 28px; display: grid; place-items: center; gap: 6px; width: 48px; height: 56px; transform: translateX(-50%); }
.down .dot { width: 6px; height: 6px; animation: fall 1.8s infinite; }
.down .dot:nth-child(2) { animation-delay: 0.2s; }
.down .dot:nth-child(3) { animation-delay: 0.4s; }
@keyframes fall { 0%, 100% { opacity: 0.25; } 35% { opacity: 1; } }

.meet { display: flex; flex-direction: column; align-items: center; gap: 24px; min-height: 100svh; padding-block: clamp(110px, 17vh, 190px) 0; text-align: center; overflow: clip; }
.meet h2 { font-size: clamp(34px, 5vw, 68px); line-height: 1.14; white-space: pre-line; text-wrap: balance; max-width: 19em; }
.meet .flex { justify-content: center; }
.faces { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 1.4vw; width: 100%; margin-top: auto; padding-block: 40px clamp(32px, 7vh, 72px); }
.faces .avatar { width: 100% !important; height: auto !important; aspect-ratio: 1; }
.lead { max-width: 62ch; font-size: 18px; text-wrap: pretty; }
.meet .lead { text-wrap: balance; }

.tagline { width: 100%; }
.film { border-top: 0; padding-top: 40px; }
.film :is(iframe, video) { display: block; width: 100%; aspect-ratio: 16 / 9; border: 0; border-radius: 18px; background: #000; }
.film p { justify-content: center; margin-top: 24px; }

.page { min-height: 90svh; max-width: 860px; margin-inline: auto; padding: clamp(120px, 20vh, 200px) max(5vw, 18px) 120px; }
.page.wide { max-width: 1200px; padding-top: clamp(80px, 10vh, 110px); }
.page.wide h1 { margin-top: 14px; font-size: clamp(38px, 5vw, 62px); }
.page h1 { font-size: clamp(42px, 6vw, 80px); line-height: 1.1; margin-block: 28px 14px; }
.unwritten { margin-top: 56px; padding-top: 28px; border-top: 1px solid var(--line); }
.text { margin-top: 56px; font-size: 18px; line-height: 1.8; }
.text :deep(:is(h2, h3)) { margin: 2em 0 0.6em; }
.text :deep(h2) { font: 400 34px/1.25 var(--serif); }
.text :deep(:is(p, li)) { margin-block: 0.7em; }
.text :deep(:is(ul, ol)) { padding-left: 1.4em; list-style: revert; }
.text :deep(:is(pre, blockquote)) { margin-block: 1.4em; padding: 18px 22px; border-left: 3px solid var(--line); overflow-x: auto; }
.text :deep(table) { display: block; overflow-x: auto; border-collapse: collapse; }
.text :deep(:is(th, td)) { padding: 10px 18px 10px 0; border-bottom: 1px solid var(--line); text-align: left; }
.text :deep(img) { max-width: 100%; height: auto; }

.band { padding-block: clamp(72px, 10vw, 150px); border-top: 1px solid var(--line); }
h2 { font-size: clamp(32px, 4.2vw, 58px); line-height: 1.14; text-wrap: balance; }
h3 { font-size: 21px; }
ul, ol { list-style: none; }
li .dot { margin-right: 12px; }

.team { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 6vw; margin-top: clamp(32px, 5vw, 64px); }
.team li { display: flex; align-items: center; gap: 28px; padding-block: 24px; border-top: 1px solid var(--line); }
.team h3 { font: 400 28px/1.3 var(--serif); }
.team p { color: var(--mute); }

.own { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 48px 6vw; align-items: center; }
.own p { margin-block: 20px; }
.own figure { position: relative; margin: 0; padding-bottom: 90px; }
.own pre { border: 1px solid var(--line); border-radius: 14px; background: var(--soft); padding: 24px; white-space: pre-wrap; }
.own .avatar { position: absolute; right: 12px; bottom: 0; }

#try .lead { margin-block: 18px 36px; }

.feature { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); gap: 28px 5vw; align-items: center; margin-block: clamp(48px, 7vw, 110px); }
.feature p { margin-block: 10px 16px; }
.feature h3 { font: 400 30px/1.25 var(--serif); }
.feature img { display: block; width: 100%; height: auto; border: 1px solid #2a2a2a; border-radius: 14px; background: #000; }
.feature img.strategy { max-width: 560px; margin-inline: auto; }
.feature li { display: flex; align-items: baseline; padding: 4px 0; }

.steps { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); margin-block: 48px 72px; }
.steps li { position: relative; padding: 28px 24px 0 0; }
.steps .dot { position: absolute; top: 0; left: 0; margin: 0; }
.steps li:not(:last-child)::before { content: ''; position: absolute; top: 4px; left: 20px; right: 10px; border-top: 2px dotted var(--off); }
.steps p { margin-top: 6px; }
.traits { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 5vw; }
.traits div { padding: 20px 0; border-top: 1px solid var(--line); }
.traits dt { font-weight: 600; }
.traits dd, .steps p { color: var(--mute); }

.start { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr); gap: 32px 5vw; align-items: start; }
.start p { margin-top: 14px; }
.docs { display: flex; flex-wrap: wrap; gap: 4px 22px; margin-top: 18px; }
.docs a { display: inline-block; padding: 6px 0; }
.code { position: relative; border: 1px solid var(--line); border-radius: 14px; background: var(--soft); }
.code .btn { position: absolute; top: 12px; right: 12px; background: var(--bg); }
pre { overflow-x: auto; font: 14px/1.8 ui-monospace, Menlo, Consolas, monospace; }
.code pre { padding: 60px 22px 22px; }

footer { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 24px; padding-block: 28px; border-top: 1px solid var(--line); }
footer p { flex: 1 1 260px; }

/* The word recedes as the page moves on. */
@supports (animation-timeline: scroll()) {
  @media (prefers-reduced-motion: no-preference) {
    .hero :is(h1, .tagline) { animation: recede linear both; animation-timeline: scroll(root); animation-range: 0 80vh; }
  }
}
@keyframes recede { to { transform: scale(0.72); opacity: 0; } }

@media (max-width: 1150px) {
  .top { gap: 16px; }
  nav { flex: 1; min-width: 0; margin: 0; gap: 20px; overflow-x: auto; scrollbar-width: none; white-space: nowrap; }
  nav a { display: inline-flex; align-items: center; min-height: 44px; }
}
@media (max-width: 860px) {
  .own, .feature, .start, .team { grid-template-columns: minmax(0, 1fr); }
  .faces { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
  .steps { grid-template-columns: minmax(0, 1fr); margin-block: 28px 40px; }
  .steps li { padding: 0 0 24px 30px; }
  .steps .dot { top: 9px; }
  .steps li:not(:last-child)::before { top: 26px; bottom: -4px; left: 3px; right: auto; border-top: 0; border-left: 2px dotted var(--off); }
}
@media (max-width: 560px) { .traits { grid-template-columns: minmax(0, 1fr); } .top .btn { display: none; } .team li { gap: 18px; } .team .avatar { width: 76px !important; height: 76px !important; } .lead { font-size: 16px; } }
</style>

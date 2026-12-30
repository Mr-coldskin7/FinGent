<script setup lang="ts">
/** 项目官网，单页静态。文字在 content.ts，截图在 shots/，演示是单独构建的回放页。 */
import { computed, onMounted, ref, watchEffect } from 'vue';
import AgentAvatar from '../components/studio/AgentAvatar.vue';
import { lang } from '../utils/i18n';
import { theme } from '../utils/theme';
import { COMMANDS, DOCS, FEATURES, HERO, NAV, REPO, STEPS, TEAM, TRAITS, doc, type Text } from './content';

const shots = import.meta.glob<string>('./shots/*.webp', { eager: true, query: '?url', import: 'default' });
const t = (text: Text) => text[lang.value === 'en' ? 1 : 0];
const shot = (name: string) => shots[`./shots/${name}-${lang.value}.webp`];
const chosen = ref(5);
const said = computed(() => TEAM[chosen.value]!);
const copied = ref(false);

watchEffect(() => {
  document.title = t(['FinGent：盯着持仓的多 Agent 风险助手', 'FinGent: agents that watch your holdings for risk']);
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
/** 演示随语言切换重新加载；它和官网同源，读同一份语言设置 */
const demoReady = ref(false);
onMounted(() => (demoReady.value = true));
</script>

<template>
  <header class="top">
    <a href="#top" class="brand">FinGent</a>
    <nav :aria-label="t(['页面导航', 'Page'])"><a v-for="n in NAV" :key="n.id" :href="`#${n.id}`">{{ t(n.name) }}</a></nav>
    <button type="button" class="quiet" @click="lang = lang === 'en' ? 'zh' : 'en'">{{ lang === 'en' ? '中文' : 'English' }}</button>
    <button type="button" class="quiet theme" :aria-label="t(['切换黑白主题', 'Switch theme'])" @click="theme = theme === 'dark' ? 'light' : 'dark'">{{ theme === 'dark' ? t(['白色', 'Light']) : t(['黑色', 'Dark']) }}</button>
    <a class="btn slim" :href="REPO">GitHub</a>
  </header>

  <main id="top">
    <section class="hero">
      <div class="words">
        <h1>{{ t(HERO.title) }}</h1>
        <p class="lead">{{ t(HERO.lead) }}</p>
        <div class="flex"><a class="btn main" href="#demo">{{ t(['看演示', 'See the demo']) }}</a><a class="btn" :href="REPO">{{ t(['在 GitHub 上查看', 'View on GitHub']) }}</a></div>
      </div>
      <div class="team">
        <button v-for="(a, i) in TEAM" :key="a.name" type="button" :aria-pressed="chosen === i" @click="chosen = i" @pointerenter="chosen = i" @focus="chosen = i">
          <AgentAvatar :name="a.name" :size="240" follow /><span>{{ t(a.label) }}</span>
        </button>
      </div>
      <p class="says" aria-live="polite"><i class="dot on" /><b>{{ t(said.label) }}</b>{{ t(said.does) }}</p>
    </section>

    <section id="features" class="band">
      <h2>{{ t(['可以做什么', 'What you can do']) }}</h2>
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
      <h2>{{ t(['一次会诊的过程', 'How a consultation works']) }}</h2>
      <ol class="steps"><li v-for="s in STEPS" :key="s.title[0]"><i class="dot on" /><h3>{{ t(s.title) }}</h3><p>{{ t(s.text) }}</p></li></ol>
      <dl class="traits"><div v-for="x in TRAITS" :key="x.title[0]"><dt>{{ t(x.title) }}</dt><dd>{{ t(x.text) }}</dd></div></dl>
    </section>

    <section id="demo" class="band">
      <div class="flex between"><h2>{{ t(['演示', 'Demo']) }}</h2><a class="btn slim" href="replay/">{{ t(['全屏打开', 'Open full screen']) }}</a></div>
      <p class="lead">{{ t(['回放一次风险会诊，从发现异常到人工确认。点「开始回放」，或直接选某一步。内容是模拟数据，不需要安装，也不会调用模型。', 'Replay one consultation, from the first signal to human confirmation. Press Start replay or pick a step. The data is simulated. Nothing to install, and no model is called.']) }}</p>
      <iframe v-if="demoReady" :key="lang + theme" src="replay/" loading="lazy" :title="t(['风险会诊回放', 'Consultation replay'])" />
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
    <a :href="REPO">GitHub</a><a :href="`${REPO}/graphs/contributors`">{{ t(['贡献者', 'Contributors']) }}</a><a :href="`${REPO}/issues`">{{ t(['反馈问题', 'Report an issue']) }}</a>
  </footer>
</template>

<style>
/* The app keeps the window still and scrolls inside; a website scrolls as usual. */
html, body, #site { height: auto; overflow: visible; }
html { scroll-behavior: smooth; scroll-padding-top: 76px; }
body { overflow-x: clip; font-size: 16px; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
</style>
<style scoped>
.top, .hero, .band, footer { padding-inline: max(5vw, 18px); }
.top { position: sticky; top: 0; z-index: 2; display: flex; align-items: center; gap: 22px; min-height: 64px; background: var(--bg); border-bottom: 1px solid var(--line); }
.brand { font: 400 24px/1 var(--serif); text-decoration: none; }
nav { display: flex; gap: 22px; margin-inline: auto; }
nav a, footer a { text-decoration: none; }
nav a:hover, footer a:hover { text-decoration: underline; }
.top .quiet { min-height: 44px; white-space: nowrap; }
a.btn { text-decoration: none; }

.hero { display: flex; flex-direction: column; min-height: calc(100svh - 64px); padding-top: clamp(32px, 6vh, 72px); overflow: clip; }
.words { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); gap: 20px 6vw; align-items: end; }
.words h1 { font-size: clamp(34px, 4.4vw, 60px); line-height: 1.12; text-wrap: balance; white-space: pre-line; grid-row: span 2; }
.lead { max-width: 62ch; }
.team { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 1vw; margin-top: auto; padding-top: clamp(28px, 6vh, 72px); }
.team button { display: flex; flex-direction: column; align-items: center; gap: 10px; color: var(--mute); }
.team button[aria-pressed="true"] { color: var(--fg); }
.team .avatar { width: 100% !important; height: auto !important; aspect-ratio: 1; opacity: 0.55; transition: opacity 0.2s; }
.team [aria-pressed="true"] .avatar { opacity: 1; }
.says { display: flex; align-items: baseline; gap: 12px; margin-block: 20px 28px; padding-top: 16px; border-top: 1px solid var(--line); }

.band { padding-block: clamp(56px, 8vw, 112px); border-top: 1px solid var(--line); }
h2 { font-size: clamp(30px, 3.4vw, 46px); line-height: 1.15; }
h3 { font-size: 20px; }
.feature { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2fr); gap: 28px 5vw; align-items: center; margin-block: clamp(36px, 5vw, 72px); }
.feature p { margin-block: 10px 16px; }
.feature img { display: block; width: 100%; height: auto; border: 1px solid #2a2a2a; border-radius: 14px; background: #000; }
.feature img.strategy { max-width: 560px; margin-inline: auto; }
ul, ol { list-style: none; }
li .dot { margin-right: 12px; }
.feature li { display: flex; align-items: baseline; padding: 4px 0; }

.steps { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); margin-block: 40px 72px; }
.steps li { position: relative; padding: 28px 24px 0 0; }
.steps .dot { position: absolute; top: 0; left: 0; margin: 0; }
.steps li:not(:last-child)::before { content: ''; position: absolute; top: 4px; left: 20px; right: 10px; border-top: 2px dotted var(--off); }
.steps p { margin-top: 6px; }
.traits { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 5vw; }
.traits div { padding: 20px 0; border-top: 1px solid var(--line); }
.traits dt { font-weight: 600; }
.traits dd, .steps p { color: var(--mute); }

.between { justify-content: space-between; }
#demo .lead { margin-block: 12px 24px; }
iframe { display: block; width: 100%; height: min(760px, 86svh); border: 1px solid var(--line); border-radius: 14px; background: var(--bg); }

.start { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr); gap: 32px 5vw; align-items: start; }
.start p { margin-top: 14px; }
.docs { display: flex; flex-wrap: wrap; gap: 4px 22px; margin-top: 18px; }
.docs a { display: inline-block; padding: 6px 0; }
.code { position: relative; border: 1px solid var(--line); border-radius: 14px; background: var(--soft); }
.code .btn { position: absolute; top: 12px; right: 12px; background: var(--bg); }
pre { overflow-x: auto; padding: 60px 22px 22px; font: 14px/1.8 ui-monospace, Menlo, Consolas, monospace; }

footer { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 24px; padding-block: 28px; border-top: 1px solid var(--line); }
footer p { flex: 1 1 260px; }

@media (max-width: 860px) {
  nav { display: none; }
  .top .quiet:not(.theme) { margin-left: auto; }
  .words, .feature, .start { grid-template-columns: minmax(0, 1fr); }
  .team { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
  .steps { grid-template-columns: minmax(0, 1fr); margin-block: 28px 40px; }
  .steps li { padding: 0 0 24px 30px; }
  .steps .dot { top: 9px; }
  .steps li:not(:last-child)::before { top: 26px; bottom: -4px; left: 3px; right: auto; border-top: 0; border-left: 2px dotted var(--off); }
}
@media (max-width: 560px) { .traits { grid-template-columns: minmax(0, 1fr); } .top { gap: 14px; } }
</style>

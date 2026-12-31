/**
 * Records one consultation for every alert of the website demo: src/site/consult-demo.json.
 * Same questions as the live demo, answered by any OpenAI-compatible model:
 * MODEL_BASE_URL=... MODEL_API_KEY=... MODEL_NAME=... node record-consult.ts
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { caseFacts, caseMessages, deskOf, readCall, waves, type CaseAsk } from './src/site/live/case.ts';

const { MODEL_BASE_URL: base, MODEL_API_KEY: key, MODEL_NAME: model } = process.env;
// As LLM/llm.py: this provider wants one id per session.
const session: Record<string, string> = /opencode/i.test(base ?? '') ? { 'x-opencode-session': crypto.randomUUID() } : {};
const demo = JSON.parse(readFileSync('src/site/overview-demo.json', 'utf8'));
async function ask(a: CaseAsk): Promise<string> {
  for (let i = 0; ; i++) {
    try {
      const r = await fetch(`${base}/chat/completions`, {
        method: 'POST', signal: AbortSignal.timeout(120_000),
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${key}`, ...session },
        body: JSON.stringify({ model, messages: caseMessages(a), temperature: 0.3 }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status} ${(await r.text()).slice(0, 300)}`);
      const text = String((await r.json()).choices[0].message.content ?? '').trim();
      if (text && (!a.role || readCall(text, a.desk).call)) return text;
      throw new Error('no conclusion');
    } catch (e) {
      if (i === 3) throw e;
    }
  }
}
const LABELS: Record<string, string> = { 'anomaly-attribution': '异动归因', 'technical-nerd': '技术面', 'morefit': '基本面', 'sentiment-analyzer': '舆情', 'risk-manager': '风控', 'aml-analyst': '交易分析员', 'aml-compliance': '合规官', 'aml-sceptic': '反方复核员' };
const out: Record<string, unknown> = {};
const todo = [...demo.order] as string[];
async function work() {
  for (let id; (id = todo.shift()); ) {
    const { alert, team } = demo.details[id];
    const desk = deskOf(alert);
    const base = { desk, facts: caseFacts(alert, team), lang: 'zh' as const };
    const roles: Record<string, ReturnType<typeof readCall>> = {};
    const said = () => Object.entries(roles).map(([name, s]) => ({ label: LABELS[name] ?? name, text: s.text }));
    for (const wave of waves(team)) {
      const heard = said();
      await Promise.all(wave.map(async (role) => (roles[role] = readCall(await ask({ ...base, role, said: heard }), desk))));
    }
    out[id] = { roles: Object.fromEntries(team.roles.map((r: string) => [r, roles[r]])), chair: (await ask({ ...base, said: said() })).replace(/\*\*/g, '') };
    console.log(id, Object.values(roles).map((s) => s.call).join(' '));
  }
}
await Promise.all(Array.from({ length: 6 }, work));
writeFileSync('src/site/consult-demo.json', `${JSON.stringify(Object.fromEntries(demo.order.map((id: string) => [id, out[id]])), null, 1)}\n`);

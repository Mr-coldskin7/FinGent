/** Runs a consultation on the website: on the free allowance first, else a recording made beforehand. The page always says which. */
import { agentLabel } from '../utils/agents';
import { lang } from '../utils/i18n';
import type { Alert, Message, Team } from '../utils/risk';
import { caseFacts, deskOf, readCall, waves, type Desk } from './live/case';
import { PROVIDERS, chat } from './live/model';

export interface Said { text: string; call: string | null }
export interface Outcome { roles: Record<string, Said>; chair: string }
export const LIVE = '这场会诊由 Cloudflare 免费额度上的开源模型实时完成，没有联网取数。';
export const RECORDED = '实时会诊暂时用不了（免费额度用完或网络不通），下面是预先录好的会诊。';
export const VOTE: Record<string, string> = { reduce: 'REDUCE', hold: 'HOLD', report: '建议上报', more: '补充资料', clear: '建议排除' };

const pause = (ms: number, signal: AbortSignal) => new Promise<void>((go, stop) => {
  const quit = () => (clearTimeout(timer), stop(signal.reason));
  const timer = setTimeout(() => (signal.removeEventListener('abort', quit), go()), ms);
  if (signal.aborted) quit();
  else signal.addEventListener('abort', quit, { once: true });
});

type Speak = (role: string | undefined, said: { label: string; text: string }[], show: (text: string) => void) => Promise<string>;

/** The same course for both: roles, those who listen to them, then the chair. */
async function meet(team: Team, desk: Desk, speak: Speak, tell: (m: Message) => void): Promise<Outcome> {
  const began = Date.now();
  const at = () => Date.now() - began;
  const roles: Record<string, Said> = {};
  for (const wave of waves(team)) {
    const heard = Object.entries(roles).map(([name, s]) => ({ label: agentLabel(name), text: s.text }));
    await Promise.all(wave.map(async (agent) => {
      tell({ type: 'stage', t_ms: at(), stage: 'agent_start', agent });
      tell({ type: 'thinking', t_ms: at(), agent });
      let shown = '';
      const raw = await speak(agent, heard, (text) => {
        const now = readCall(text, desk).text;
        if (now.startsWith(shown) && now.length > shown.length) tell({ type: 'reasoning', t_ms: at(), agent, text: now.slice(shown.length) });
        shown = now;
      });
      const s = (roles[agent] = readCall(raw, desk));
      if (!s.text || !s.call) throw new Error('no conclusion');
      tell({ type: 'stage', t_ms: at(), stage: 'agent_done', agent, vote: VOTE[s.call] });
    }));
  }
  tell({ type: 'stage', t_ms: at(), stage: desk === 'bank' ? 'aml_summary' : 'voting' });
  const chair = await speak(undefined, Object.entries(roles).map(([name, s]) => ({ label: agentLabel(name), text: s.text })), () => {});
  return { roles, chair: chair.replace(/\*\*/g, '').trim() };
}

export async function consult(alert: Alert, team: Team, tell: (m: Message) => void, note: (text: string) => void, signal: AbortSignal): Promise<Outcome> {
  const desk = deskOf(alert);
  const free = PROVIDERS.find((p) => p.free);
  if (free) {
    // One failure ends the whole attempt: live and recorded opinions are never mixed.
    const tries = new AbortController();
    const both = AbortSignal.any([signal, tries.signal, AbortSignal.timeout(90_000)]);
    try {
      const facts = caseFacts(alert, team);
      const live = await meet(team, desk, (role, said, show) => chat(free, '', '', { desk, facts, lang: lang.value, role, said }, (t) => !both.aborted && show(t), both), (m) => !both.aborted && tell(m));
      note(LIVE);
      return live;
    } catch (e) {
      if (signal.aborted) throw e;
      tries.abort();
      tell({ type: 'restart' });
    }
  }
  note(RECORDED);
  const saved = (await import('./consult-demo.json')).default as unknown as Record<string, Outcome>;
  const tape = saved[alert.alert_id];
  if (!tape) throw new Error('这条预警没有录好的会诊');
  return meet(team, desk, async (role, _said, show) => {
    const text = role ? tape.roles[role]!.text : tape.chair;
    const start = 400 + Math.random() * 900;
    await pause(start, signal);
    for (let i = 0; role && i < text.length; i += 8) {
      show(text.slice(0, i + 8));
      await pause(70, signal);
    }
    return role ? `${text}\nCALL: ${tape.roles[role]!.call}` : text;
  }, tell);
}

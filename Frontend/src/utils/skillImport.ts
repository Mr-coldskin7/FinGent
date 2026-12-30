/** 把本地的 skill（文件夹、SKILL.md 或 zip）交给后端读成角色草稿；不保存。 */
import { tx } from './i18n';
import { call, type AgentSpec } from './studio';

export type Imported = Pick<AgentSpec, 'display_name' | 'description' | 'instructions' | 'tools'> & { files: Record<string, string>; notes: string[] };

const TEXT = /\.(md|txt|json|ya?ml|csv)$/i;
const SKIP = /(^|\/)(\.|node_modules\/|__pycache__\/|__MACOSX\/)/;
const MAX_BYTES = 6_000_000;
const MAX_ENTRIES = 3000;

const base64 = (file: Blob) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',')[1] ?? '');
    reader.onerror = () => reject(new Error(tx('文件读取失败')));
    reader.readAsDataURL(file);
  });

export async function readSkills(picked: File[]): Promise<Imported[]> {
  const all = picked.map((file) => ({ file, path: file.webkitRelativePath || file.name })).filter((f) => !SKIP.test(f.path));
  if (!all.length) throw new Error(tx('没有找到 SKILL.md'));
  // 脚本和图片只报文件名，内容不上传
  const wanted = (f: { path: string }) => TEXT.test(f.path) || /\.(zip|skill)$/i.test(f.path);
  if (all.length > MAX_ENTRIES || all.filter(wanted).reduce((n, f) => n + f.file.size, 0) > MAX_BYTES) {
    throw new Error(tx('文件太多或太大，请只选 skill 所在的文件夹'));
  }
  const files = await Promise.all(all.map(async (f) => ({ path: f.path, data: wanted(f) && f.file.size ? await base64(f.file) : '' })));
  return (await call<{ skills: Imported[] }>('/studio/import', 'POST', { files })).skills;
}

import { build } from 'vite'
import vue from '@vitejs/plugin-vue'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'

// Single HTML file with embedded script, CSS & fixture, for file:// and project Pages.
const [bundle] = await build({
  configFile: false,
  publicDir: false,
  plugins: [vue()],
  define: { 'process.env.NODE_ENV': JSON.stringify('production') },
  build: {
    write: false,
    lib: { entry: resolve('src/replay/main.ts'), name: 'FinGentReplay', formats: ['iife'] },
  },
})
const js = bundle.output.find((o) => o.type === 'chunk' && o.isEntry).code
const css = bundle.output
  .filter((o) => o.type === 'asset' && o.fileName.endsWith('.css'))
  .map((o) => o.source)
  .join('\n')
if (!css) throw Error('No CSS in the replay bundle')
const icon = encodeURIComponent((await readFile('public/favicon.svg', 'utf8')).trim())
const html = `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,${icon}">
<meta name="theme-color" content="#000000"><title>FinGent · 风险指挥中心</title>
<style>
${css}
#replay{height:100vh;height:100dvh;display:flex}</style></head>
<body><div id="replay"></div><script>${js.replace(/<\/script/gi, '<\\/script')}</script></body></html>`
await mkdir('dist/replay', { recursive: true })
await writeFile('dist/replay/index.html', html)
console.log('Built dist/replay/index.html')

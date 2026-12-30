import { build } from 'vite'
import vue from '@vitejs/plugin-vue'
import { existsSync } from 'node:fs'
import { cp, mkdir, rename } from 'node:fs/promises'
import { resolve } from 'node:path'
import './build-replay.mjs'

// Project website: dist/site/index.html, with the replay page as its demo in dist/site/replay/.
// Relative URLs, so it works under any path, such as GitHub Pages' /FinGent/.
const free = process.env.VITE_FREE_API
// The page may only connect to the hosts its security policy names.
const allowFree = {
  name: 'allow-free-api',
  transformIndexHtml: (html) => (free ? html.replace("connect-src 'self'", `connect-src 'self' ${new URL(free).origin}`) : html),
}
await build({
  configFile: false,
  base: './',
  plugins: [vue(), allowFree],
  build: { outDir: 'dist/site', emptyOutDir: true, rollupOptions: { input: resolve('site.html') } },
})
await rename('dist/site/site.html', 'dist/site/index.html')
await mkdir('dist/site/replay', { recursive: true })
await cp('dist/replay/index.html', 'dist/site/replay/index.html')
for (const file of ['monitor.json', 'eval-news.json', 'rss.json']) {
  if (existsSync(`public/${file}`)) await cp(`public/${file}`, `dist/site/${file}`)
}
console.log('Built dist/site/')

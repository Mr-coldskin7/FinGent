import { build } from 'vite'
import vue from '@vitejs/plugin-vue'
import { cp, mkdir, rename } from 'node:fs/promises'
import { resolve } from 'node:path'
import './build-replay.mjs'

// Project website: dist/site/index.html, with the replay page as its demo in dist/site/replay/.
// Relative URLs, so it works under any path, such as GitHub Pages' /FinGent/.
await build({
  configFile: false,
  base: './',
  plugins: [vue()],
  build: { outDir: 'dist/site', emptyOutDir: true, rollupOptions: { input: resolve('site.html') } },
})
await rename('dist/site/site.html', 'dist/site/index.html')
await mkdir('dist/site/replay', { recursive: true })
await cp('dist/replay/index.html', 'dist/site/replay/index.html')
console.log('Built dist/site/')

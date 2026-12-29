import { createApp } from 'vue'
import Replay from './Replay.vue'
import { parseReplay } from './model'
import css from './replay.css?inline'
const style = document.createElement('style')
style.textContent = css
document.head.appendChild(style)
// Optional, reviewed public artifact only. Static import works without fetch or a server.
const release = import.meta.glob('./release.json', { eager: true, import: 'default' })
const run = './release.json' in release ? parseReplay(release['./release.json']) : undefined
createApp(Replay, { run }).mount('#replay')

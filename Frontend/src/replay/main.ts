import { createApp } from 'vue'
import '../style.css'
import '../utils/theme'
import Replay from './Replay.vue'
// Static site entry: the same page the FinGent app shows under 风险指挥中心.
createApp(Replay).mount('#replay')

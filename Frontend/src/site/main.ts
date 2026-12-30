import { createApp } from 'vue';
import '../style.css';
import '../utils/theme';
import Site from './Site.vue';

// Visitors may type an API key here, so never stay on plain http.
if (location.protocol === 'http:' && location.hostname !== 'localhost') location.protocol = 'https:';

createApp(Site).mount('#site');

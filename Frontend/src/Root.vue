<script setup lang="ts">
/** 先登录，再加载应用。换账号时整个应用重建。 */
import App from './App.vue';
import LoginPage from './components/LoginPage.vue';
import { user } from './utils/account';
</script>

<template>
  <App v-if="user" :key="user.id" :user="user" />
  <LoginPage v-else />
</template>

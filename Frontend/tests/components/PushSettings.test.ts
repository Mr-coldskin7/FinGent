import { flushPromises, mount, type VueWrapper } from '@vue/test-utils';
import { afterEach, expect, it, vi } from 'vitest';
import SettingsPanel from '../../src/components/settings/SettingsPanel.vue';
import EnvForm from '../../src/components/settings/EnvForm.vue';
import PushSettings from '../../src/components/settings/PushSettings.vue';
import { lang } from '../../src/utils/i18n';

let wrapper: VueWrapper;
afterEach(() => {
  wrapper.unmount();
  lang.value = 'zh';
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

async function click(text: string) {
  const button = wrapper.findAll('button').find((b) => b.text() === text);
  expect(button?.attributes('disabled')).toBeUndefined();
  await button!.trigger('click');
  await flushPromises();
}

async function setup() {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
  const state = {
    bridge_ready: true, logged_in: false, owner_count: 0, context_fresh: false,
    login_in_progress: false, bind_in_progress: false, last_event: '',
  };
  const status = { channels: { feishu: true, wecom: true, ilink: false }, ilink: state };
  const requests: { path: string; body: unknown }[] = [];
  const respond = (data: object) => new Response(JSON.stringify(data));
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    const path = new URL(url).pathname.replace('/api/v1', '');
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    requests.push({ path, body });
    switch (path) {
      case '/settings':
        return respond({
          fields: [{ key: 'ILINK_BRIDGE_PATH', value: 'ilink.py', group: 'push', kind: 'text' }],
          agents: [], presets: {}, restart: [],
        });
      case '/push/status': return respond(status);
      case '/push/ilink/qrcode':
        state.login_in_progress = true;
        return respond({ success: true, qr_data_url: 'data:image/png;base64,ZmFrZQ==', message: '请使用手机微信扫描二维码确认登录' });
      case '/push/ilink/bind':
        state.bind_in_progress = true;
        return respond({ success: true, message: '微信绑定进行中，请向机器人发送一条消息' });
      case '/push/ilink/poll':
        state.context_fresh = true;
        return respond({ success: true, status, message: '消息已同步' });
      case '/push/test':
        return respond({ results: ['feishu', 'wecom', 'ilink'].map((channel) => ({
          channel, push_id: channel, sent_at: '2026-12-30T18:20:00+08:00', status: body.dry_run ? 'dry_run' : 'sent',
        })) });
      case '/push/ilink/logout':
        Object.assign(state, { logged_in: false, owner_count: 0, context_fresh: false });
        return respond({ success: true, message: '已清除本机微信 iLink 登录态与绑定信息' });
      default: throw new Error(path);
    }
  });
  vi.stubGlobal('fetch', fetchMock);
  wrapper = mount(SettingsPanel);
  await flushPromises();
  await click('推送通知');
  return { state, requests };
}

async function tick() {
  await vi.advanceTimersByTimeAsync(2000);
  await flushPromises();
}

it('推送分组同时显示环境表单和面板，扫码、绑定和同步后更新状态', async () => {
  const { state, requests } = await setup();
  expect(wrapper.findComponent(EnvForm).exists()).toBe(true);
  expect(wrapper.findComponent(PushSettings).exists()).toBe(true);
  expect(wrapper.find('#ILINK_BRIDGE_PATH').exists()).toBe(true);
  await click('扫码登录微信');
  expect(wrapper.get('img').attributes('src')).toMatch(/^data:image\/png;base64,/);
  await tick();
  expect(wrapper.find('img').exists()).toBe(true);
  state.logged_in = true;
  state.login_in_progress = false;
  await tick();
  expect(wrapper.find('img').exists()).toBe(false);
  expect(wrapper.text()).toContain('微信登录成功');
  await click('开启微信绑定');
  state.owner_count = 1;
  state.bind_in_progress = false;
  await tick();
  expect(wrapper.text()).toContain('已绑定 1 位接收人');
  await click('同步消息并刷新会话');
  expect(wrapper.text()).toContain('会话有效');
  const logout = () => requests.filter((r) => r.path === '/push/ilink/logout');
  await click('清除本机微信绑定');
  expect(logout()).toHaveLength(0);
  await click('确认清除');
  expect(logout()).toHaveLength(1);
  expect(wrapper.text()).toContain('未登录');
});

it('三渠道发送与预览分开提交，展示回执和时间', async () => {
  const { requests } = await setup();
  await click('发送测试预警');
  expect(requests[requests.length - 1]).toEqual({ path: '/push/test', body: { dry_run: false } });
  expect(wrapper.text()).toContain('企业微信 · sent · 2026-12-30');
  expect(wrapper.findAll('time')).toHaveLength(3);
  await click('试运行预览');
  expect(requests[requests.length - 1]?.body).toEqual({ dry_run: true });
  expect(wrapper.text()).toContain('dry_run');
});

it('切换分组后停止轮询，英文界面翻译扫码提示', async () => {
  const { requests } = await setup();
  lang.value = 'en';
  await flushPromises();
  await click('Sign in with WeChat QR code');
  expect(wrapper.text()).toContain('Scan the QR code with WeChat');
  lang.value = 'zh';
  await flushPromises();
  await click('语言与外观');
  expect(wrapper.findComponent(PushSettings).exists()).toBe(false);
  const count = requests.length;
  await tick();
  expect(requests).toHaveLength(count);
});

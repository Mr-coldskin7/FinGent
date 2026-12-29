import { defineConfig, mergeConfig } from 'vitest/config';
import viteConfig from './vite.config';

// 单测与组件测试：happy-dom 模拟浏览器，数据全部写死，不连后端
export default mergeConfig(
  viteConfig,
  defineConfig({
    test: {
      environment: 'happy-dom',
      // 测试里渲染的是不可信 HTML：禁止 happy-dom 真的去加载脚本 / iframe / 图片等外部资源
      environmentOptions: {
        happyDOM: {
          settings: {
            disableJavaScriptEvaluation: true,
            disableJavaScriptFileLoading: true,
            disableCSSFileLoading: true,
            disableIframePageLoading: true,
            handleDisabledFileLoadingAsSuccess: true,
          },
        },
      },
      include: ['tests/**/*.test.ts'],
      restoreMocks: true,
      unstubGlobals: true,
      setupFiles: ['tests/setup.ts'],
    },
  }),
);

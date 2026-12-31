/** 设置页的分组与说明。能改哪些项、默认值和校验以后端 env_settings.py 为准。 */
export interface EnvField {
  key: string;
  group: string;
  kind: 'text' | 'secret' | 'number' | 'int' | 'bool' | 'select' | 'url' | 'date' | 'json';
  set: boolean;
  restart: boolean;
  /** 密钥没有 value：后端只说有没有填 */
  value?: string;
  default?: string;
  options?: string[];
  min?: number;
  max?: number;
}

export const GROUPS: Record<string, { title: string; about: string }> = {
  model: { title: '模型', about: '所有角色共用。接口需要兼容 OpenAI 格式。' },
  data: { title: '数据源', about: '行情、新闻、宏观数据的 Key。没填的来源会自动跳过。' },
  risk: { title: '会诊与投票', about: '谁参加会诊，投票怎样变成结论。' },
  backtest: { title: '回测', about: 'Agent 回测的用量上限和防作弊依据。' },
  engine: { title: '编排引擎', about: '谁来决定分析流程。' },
  push: { title: '推送通知', about: '预警和新闻可以发到飞书、企业微信、邮箱和微信，填好一个就能用。' },
  rag: { title: '财报检索', about: '年报原文检索用的本地向量模型。' },
  storage: { title: '缓存与存储', about: '结果缓存多久，数据存在哪里。' },
  server: { title: '服务器与安全', about: '后端监听的地址和访问控制。改错可能连不上后端，那时直接改 .env。' },
  debug: { title: '日志与调试', about: '运行追踪和模拟日期。' },
};

/** [名称, 补充说明] */
export const FIELD_TEXT: Record<string, [string, string?]> = {
  QIANWEN_API_KEY: ['API Key'],
  MODEL_BASE_URL: ['接口地址'],
  MODEL_NAME: ['模型名称'],
  MODEL_TEMPERATURE: ['温度', '越低越稳定'],
  FMP_API_KEY: ['FMP Key', '美股财务数据'],
  TIINGO_API_KEY: ['Tiingo Key', '美股行情备用来源'],
  BOCHA_API_KEY: ['博查 Key', '联网搜索新闻'],
  FRED_API_KEY: ['FRED Key', '美国宏观数据日历'],
  SEC_USER_AGENT: ['SEC 请求标识', 'SEC 要求写明名称和邮箱，下载年报时使用'],
  FINGENT_RISK_PANEL: ['个股会诊的角色'],
  FINGENT_MACRO_PANEL: ['宏观事件会诊的角色'],
  FINGENT_RISK_DEBATE: ['意见不一致时，让正反双方辩论'],
  FINGENT_AGENT_TIMEOUT_S: ['单个角色最长用时（秒）', '超时的角色按观望计'],
  VOTE_STRONG_THRESHOLD: ['强烈买入 / 卖出的门槛', '加权票数占比'],
  VOTE_MAJORITY_THRESHOLD: ['买入 / 卖出的门槛', '加权票数占比'],
  VOTE_REDUCE_THRESHOLD: ['减仓的门槛', '加权票数占比'],
  FINGENT_ENGINE: ['引擎', 'langgraph 按固定流程走；agentic 由主分析师自己分派任务'],
  FINGENT_AGENTIC_THINKING: ['agentic：让模型先思考再回答'],
  FINGENT_AGENTIC_PERSIST_SKILLS: ['agentic：保留它自己创建的角色'],
  FINGENT_AGENTIC_MAX_CONCURRENCY: ['agentic：同时工作的角色数'],
  FINGENT_AGENTIC_TIME_BUDGET_S: ['agentic：一次分析最长用时（秒）'],
  BACKTEST_MAX_CONCURRENT: ['同时运行的回测数'],
  BACKTEST_TIMEOUT: ['一次回测最长用时（秒）'],
  BACKTEST_MAX_MODEL_CALLS: ['默认模型调用上限'],
  BACKTEST_MAX_MODEL_CALLS_LIMIT: ['页面上最多能填到多少次'],
  BACKTEST_MODEL_CUTOFFS: ['模型知识截止日', '用来标出模型可能见过的行情，例如 {"qwen-max": "2024-06-01"}'],
  BACKTEST_CACHE_DIR: ['回测缓存目录'],
  FEISHU_WEBHOOK_URL: ['飞书机器人地址'],
  FEISHU_WEBHOOK_SECRET: ['飞书签名密钥'],
  WECOM_WEBHOOK_URL: ['企业微信机器人地址'],
  SMTP_USER: ['发件邮箱', '用你自己的邮箱发出，例如 QQ、163、Gmail'],
  SMTP_PASSWORD: ['邮箱授权码', '在邮箱网页版的设置里开启 SMTP 后得到，不是登录密码'],
  PUSH_EMAIL_TO: ['收件邮箱', '多个用逗号隔开，留空就发给发件邮箱自己'],
  SMTP_HOST: ['邮件服务器', 'QQ、163、126、新浪、Gmail 会自动识别，公司邮箱要填'],
  SMTP_PORT: ['邮件服务器端口', '通常是 465，也有用 587 的'],
  ILINK_BRIDGE_PATH: ['微信 iLink 桥接脚本路径', '指向 wechat-ilink-muse-bridge 的 ilink.py，用微信扫码绑定后主动推送预警'],
  ILINK_DATA_DIR: ['微信 iLink 会话目录', '存放本地扫码登录态与绑定白名单，请勿提交到仓库'],
  OLLAMA_BASE_URL: ['Ollama 地址'],
  RAG_EMBED_MODEL: ['向量模型', '换模型后需要重新建立索引'],
  FINGENT_DATABASE_URL: ['历史记录数据库', '对话和回测存在这里。留空用本机 SQLite；也可以填 MySQL，例如 mysql+pymysql://用户@主机:3306/fingent?charset=utf8mb4，密码写在用户名后面、用冒号隔开。保存时会试连'],
  CACHE_BACKEND: ['缓存位置'],
  CACHE_DEFAULT_TTL: ['内存缓存时长（秒）'],
  CACHE_REDIS_TTL: ['Redis 缓存时长（秒）'],
  REDIS_URL: ['Redis 地址'],
  FINGENT_CHECKPOINTER: ['对话进度存在哪里', 'memory 重启后丢失；sqlite 存进本机文件，重启后还在；redis 需要另外运行 Redis'],
  FINGENT_MEMORY_DB: ['记忆数据库'],
  FINGENT_SENTINEL_DB: ['哨兵数据库'],
  FINGENT_AGENTIC_DB: ['agentic 对话数据库', '留空则只存在内存里'],
  API_HOST: ['监听地址', '127.0.0.1 只允许本机访问；0.0.0.0 允许其他设备，需要同时设置访问令牌'],
  API_PORT: ['端口'],
  CORS_ORIGINS: ['允许访问的网页地址', '多个地址用英文逗号分开'],
  FINGENT_API_TOKEN: ['访问令牌', '至少 16 位。保存后这个浏览器会自动使用新令牌'],
  FINGENT_REQUIRE_LOGIN: ['必须登录账号', '关掉后所有人共用一份数据，已有账号里的数据不会丢，但要重新打开才能看到'],
  FINGENT_OTEL: ['记录运行追踪'],
  FINGENT_OTEL_INCLUDE_CONTENT: ['追踪里包含提问和回答原文'],
  FINGENT_OTEL_TRACE_DIR: ['追踪文件目录'],
  OTEL_EXPORTER_OTLP_ENDPOINT: ['另外发送到 OTLP 地址'],
  FINGENT_SIMULATED_DATE: ['模拟日期', '让系统以为今天是这一天；设置后不能回测'],
};

'use strict';
// Chat panel module. Loads after app.js and reuses its globals (h, icon, api,
// toast, copy, state, account, activeRoutes, routes, navigate, openEditor, openModelPicker).
// Rendering pipeline follows a strict sanitize-then-format order: raw model strings
// are escaped with h() before any markdown transform, and inline code spans are
// isolated before bold/italic/link passes so code syntax is never corrupted.
(() => {
  if (typeof paths !== 'undefined') {
    paths.image = '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10" r="1.5"/><path d="m21 15-5-5L5 21"/>';
    paths.sidebar = '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/>';
    paths.stop = '<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>';
    paths.chevronDown = '<path d="m6 9 6 6 6-6"/>';
    paths.retry = '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>';
    paths.spark = '<path d="M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1m0-12.8-2.1 2.1m-8.6 8.6-2.1 2.1"/>';
    paths.chat = '<path d="M21 12a8 8 0 0 1-8 8H5l-2 2v-6a8 8 0 1 1 18-4Z"/>';
  }

  const SIDEBAR_KEY = 'mako-chat-sidebar';
  const THINKING_KEY = 'mako-chat-thinking';
  const THINKING_MODE_KEY = 'mako-chat-thinking-mode';
  const loadSidebarPref = () => {
    try { return typeof window !== 'undefined' && window.localStorage ? window.localStorage.getItem(SIDEBAR_KEY) !== 'collapsed' : true; } catch { return true; }
  };
  const saveSidebarPref = open => {
    try { if (typeof window !== 'undefined' && window.localStorage) window.localStorage.setItem(SIDEBAR_KEY, open ? 'open' : 'collapsed'); } catch {}
  };
  const loadThinkingMode = () => {
    try {
      if (typeof window === 'undefined' || !window.localStorage) return 'low';
      const v = window.localStorage.getItem(THINKING_MODE_KEY);
      if (v === 'low' || v === 'high' || v === 'off') return v;
      return window.localStorage.getItem(THINKING_KEY) === '0' ? 'off' : 'low';
    } catch { return 'low'; }
  };
  const saveThinkingMode = mode => {
    try { if (typeof window !== 'undefined' && window.localStorage) window.localStorage.setItem(THINKING_MODE_KEY, mode); } catch {}
  };
  const thinkingModeMeta = mode => {
    if (mode === 'high') {
      return { label: '深思', active: true, effort: 'high', enable: true, title: '深度思考（适合复杂代码与数学推理；点击切换为快速回答）' };
    }
    if (mode === 'off') {
      return { label: '快答', active: false, effort: 'off', enable: false, title: '快速回答（跳过思考直接输出；点击切换为均衡思考）' };
    }
    return { label: '思考', active: true, effort: 'low', enable: true, title: '均衡思考（默认：简明推理后快速输出正文；点击切换为深度思考）' };
  };

  const Chat = {
    chats: [],
    messages: [],
    currentId: null,
    selectedAlias: '',
    draft: '',
    drafts: new Map(),
    images: [],
    search: '',
    sidebarOpen: loadSidebarPref(),
    thinkingMode: loadThinkingMode(),
    streaming: false,
    abort: null,
    loaded: false,
    loadingList: false,
    loadingMessages: false,
    pinnedToBottom: true,
    pendingDelete: null,
    pendingTimer: 0,
    renamingId: null,
    dragDepth: 0,
    streamStartAt: 0,
    reasonStartAt: 0,
    reasonDurationMs: 0,
    reasoningToggledByUser: false,
    reasoningCollapsedAuto: false,
  };

  // Delegate sanitize-first Markdown rendering to the reusable /kit/markdown.js module.
  const mdKit = globalThis.DesktopMarkdown || (typeof require === 'function' ? require('../kit/markdown.js') : null);
  function escapeHtml(v) {
    if (mdKit) return mdKit.escapeHtml(v);
    return typeof h === 'function'
      ? h(v)
      : String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function getIcon(name) {
    return typeof icon === 'function' ? icon(name) : '';
  }
  function inlineMd(raw) {
    return mdKit ? mdKit.inlineMd(raw) : escapeHtml(raw);
  }
  function renderMarkdown(src) {
    return mdKit ? mdKit.renderMarkdown(src, { copyIconHtml: getIcon('copy') }) : `<p>${escapeHtml(src)}</p>`;
  }

  function formatNativeStats(stats) {
    if (!stats || typeof stats !== 'object') return '';
    const parts = [];
    if (typeof stats.decode_tps === 'number' && Number.isFinite(stats.decode_tps) && stats.decode_tps > 0) {
      parts.push(`${stats.decode_tps.toFixed(1)} tok/s`);
    }
    if (typeof stats.ttft_ms === 'number' && Number.isFinite(stats.ttft_ms) && stats.ttft_ms > 0) {
      const ms = stats.ttft_ms;
      parts.push(ms >= 1000 ? `首字 ${(ms / 1000).toFixed(2)} s` : `首字 ${Math.round(ms)} ms`);
    }
    const specMode = typeof stats.spec_mode === 'string' ? stats.spec_mode.toLowerCase().trim() : '';
    const isDFlash = specMode.startsWith('dflash2') || Boolean(stats.dflash_enabled);
    const meanLen = typeof stats.mean_accept_len === 'number' && Number.isFinite(stats.mean_accept_len)
      ? stats.mean_accept_len
      : 0;
    if (isDFlash && meanLen > 1) {
      parts.push(`DFlash2 ${meanLen.toFixed(1)}×`);
    } else if (!isDFlash && typeof stats.mtp_accept_rate === 'number' && Number.isFinite(stats.mtp_accept_rate) && stats.mtp_accept_rate > 0) {
      const pct = stats.mtp_accept_rate <= 1 ? stats.mtp_accept_rate * 100 : stats.mtp_accept_rate;
      parts.push(`MTP ${Math.round(pct)}%`);
    }
    if (typeof stats.cached_prefix_tokens === 'number' && Number.isFinite(stats.cached_prefix_tokens) && stats.cached_prefix_tokens > 0) {
      parts.push(`前缀复用 ${Math.round(stats.cached_prefix_tokens)}`);
    }
    return parts.join(' · ');
  }

  function formatWaitElapsed(ms) {
    const secs = Math.floor(Number(ms) / 1000);
    if (!Number.isFinite(secs) || secs < 1) return '';
    if (secs < 60) return `${secs}s`;
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m}m ${String(s).padStart(2, '0')}s`;
  }

  function formatThroughput(bps) {
    const n = Number(bps);
    if (!Number.isFinite(n) || n <= 0) return '';
    const mib = n / (1024 ** 2);
    if (mib >= 1024) return `${(mib / 1024).toFixed(2)} GiB/s`;
    if (mib >= 10) return `${Math.round(mib)} MiB/s`;
    return `${mib.toFixed(1)} MiB/s`;
  }

  function softMoeStageTitle(sub) {
    if (sub === 'soft_moe_transcode') return '首次构建 2-bit 冷专家缓存';
    if (sub === 'soft_moe_bind') return '正在装载软分层双池权重';
    return '';
  }

  function formatWaitingStage(stage, stageTokens, elapsedMs, stageMeta) {
    const sec = formatWaitElapsed(elapsedMs);
    const suffix = sec ? ` · ${sec}` : '';
    const tokens = Number(stageTokens);
    const doneTokens = Number(stageMeta?.doneTokens) || 0;
    const tokText = Number.isFinite(tokens) && tokens > 0
      ? (doneTokens > 0
          ? ` (${Math.min(Math.round(doneTokens), Math.round(tokens))} / ${Math.round(tokens)} tokens)`
          : ` (${Math.round(tokens)} tokens)`)
      : '';
    if (stage === 'waking') {
      return `正在唤醒本机 Metal 推理引擎${suffix}…`;
    }
    if (stage === 'connecting') {
      const prov = stageMeta?.provider ? ` ${stageMeta.provider}` : '';
      return prov ? `正在连接${prov}${suffix}…` : `正在建立连接${suffix}…`;
    }
    if (stage === 'loading') {
      const sub = String(stageMeta?.subphase || '');
      const total = Number(stageMeta?.totalBytes) || 0;
      const done = Math.min(total, Math.max(0, Number(stageMeta?.doneBytes) || 0));
      const ext = Boolean(stageMeta?.externalVolume);
      const bps = Number(stageMeta?.readBps) || 0;
      const totalLayers = Number(stageMeta?.totalLayers) || 0;
      const doneLayers = Math.min(totalLayers, Math.max(0, Number(stageMeta?.doneLayers) || 0));
      const softTitle = softMoeStageTitle(sub);
      if (softTitle) {
        const layers = totalLayers > 0 ? ` (${doneLayers}/${totalLayers} 层)` : '';
        return `${softTitle}${layers}${suffix}…`;
      }
      if (sub === 'gguf_meta' && total <= 0) {
        return `正在解析模型结构与初始化 Metal 算子缓存${suffix}…`;
      }
      if (sub === 'metal_bind' && totalLayers > 0) {
        return `正在绑定 GPU 层权重与重排量化矩阵 (${doneLayers}/${totalLayers} 层)${suffix}…`;
      }
      if (sub === 'ollama_load') {
        const sizeLabel = total > 0 ? ` (${(total / (1024 ** 3)).toFixed(1)} GiB)` : '';
        return `首次加载 · Ollama 正在从磁盘载入模型权重${sizeLabel}${suffix}…`;
      }
      if (sub === 'local_load') {
        return `本机引擎正在载入模型权重或准备上下文${suffix}…`;
      }
      if (total > 0) {
        const doneGiB = (done / (1024 ** 3)).toFixed(1);
        const totalGiB = (total / (1024 ** 3)).toFixed(1);
        const pct = Math.min(100, Math.round((done / total) * 100));
        const speed = formatThroughput(bps);
        const detail = speed ? `${pct}% · ${speed}` : `${pct}%`;
        const base = ext ? '正在从外置盘顺序预热模型权重' : '正在载入模型权重至统一内存';
        const slowHint = ext && Number(elapsedMs) >= 3000 && bps > 0 && bps < 150 * 1024 * 1024
          ? '（检测到慢速 USB 接口，建议使用 USB 3.2 / 雷电移动固态）'
          : '';
        return `${base} ${doneGiB} / ${totalGiB} GiB (${detail})${suffix}${slowHint}…`;
      }
      if (ext) return `正在从外置盘顺序预热模型权重${suffix}…`;
      return `正在从磁盘载入模型权重至统一内存${suffix}…`;
    }
    if (stage === 'vision_encode') return '正在解析图片…';
    if (stage === 'prefill') return `正在预填充上下文${tokText}${suffix}…`;
    if (stage === 'queued') return `正在等待上一条本地推理完成${suffix}…`;
    return `正在等待模型响应${suffix}…`;
  }

  function formatIntComma(n) {
    const num = Math.round(Number(n));
    if (!Number.isFinite(num) || num <= 0) return '0';
    return num.toLocaleString('en-US');
  }

  function describeWaitingStage(stage, stageTokens, elapsedMs, stageMeta) {
    const meta = stageMeta && typeof stageMeta === 'object' ? stageMeta : {};
    const phase = String(stage || '');
    const sub = String(meta.subphase || '');
    const elapsed = formatWaitElapsed(elapsedMs);
    const elapsedNum = Number(elapsedMs) || 0;
    const provider = String(meta.provider || '').trim();
    const isColdStage = phase === 'waking' || phase === 'loading' || Boolean(meta.coldLoad);
    const tokens = Math.max(0, Math.round(Number(stageTokens) || 0));
    const doneTokens = Math.min(tokens || Infinity, Math.max(0, Math.round(Number(meta.doneTokens) || 0)));
    const cachedTokens = Math.max(0, Math.round(Number(meta.cachedTokens) || 0));
    const totalBytes = Number(meta.totalBytes) || 0;
    const doneBytes = Math.min(totalBytes, Math.max(0, Number(meta.doneBytes) || 0));
    const bps = Number(meta.readBps) || 0;
    const ext = Boolean(meta.externalVolume);
    const totalLayers = Math.max(0, Math.round(Number(meta.totalLayers) || 0));
    const doneLayers = Math.min(totalLayers, Math.max(0, Math.round(Number(meta.doneLayers) || 0)));

    // Only expand the staged progress card for real cold loads/queueing, long warm
    // prefill (>= 1.8s), or long remote waits (>= 3.0s). Fast warm turns stay inline.
    const isCard = isColdStage
      || phase === 'queued'
      || (phase === 'prefill' && elapsedNum >= 1800)
      || elapsedNum >= 3000;
    let pillLabel = (isColdStage || elapsedNum >= 2500) ? '等待响应' : '生成中';
    let title = '正在等待模型响应';
    let detail = '';
    let hint = '';
    let hintTone = '';
    let progress = { mode: isCard ? 'indeterminate' : 'none', percent: 0 };

    if (phase === 'waking') {
      pillLabel = '启动引擎';
      title = '正在启动本机 Metal 推理引擎';
      detail = '初始化本地推理进程与统一内存上下文';
      hint = '首次唤醒引擎约需 1–2 秒';
      progress = { mode: 'indeterminate', percent: 0 };
    } else if (phase === 'loading') {
      pillLabel = '加载模型';
      const softTitle = softMoeStageTitle(sub);
      if (softTitle) {
        title = softTitle;
        if (totalLayers > 0) {
          detail = `${doneLayers}/${totalLayers} 层`;
          progress = { mode: 'determinate', percent: Math.round(doneLayers / totalLayers * 100) };
        }
      } else if (sub === 'metal_bind') {
        title = '首次加载模型 · 初始化 GPU 层权重';
        if (totalLayers > 0) {
          const pct = Math.min(100, Math.max(2, Math.round((doneLayers / totalLayers) * 100)));
          detail = `重排量化矩阵并绑定 Metal 驻留集 · 第 ${doneLayers} / ${totalLayers} 层`;
          progress = { mode: 'determinate', percent: pct };
        } else {
          detail = '重排量化矩阵并提交 Metal 驻留集';
          progress = { mode: 'indeterminate', percent: 0 };
        }
        hint = '即将完成模型装载并进入上下文预填充';
      } else if (sub === 'ollama_load') {
        title = '首次加载模型权重至内存';
        detail = totalBytes > 0
          ? `Ollama 正在从磁盘读取 ${(totalBytes / (1024 ** 3)).toFixed(1)} GiB 模型权重`
          : 'Ollama 正在从磁盘读取模型权重至统一内存';
        hint = '大模型首次冷启动通常需 20–40 秒，驻留内存后后续对话秒级响应';
        progress = { mode: 'indeterminate', percent: 0 };
      } else if (sub === 'local_load') {
        title = '本机服务正在准备模型';
        detail = `${provider || '本地引擎'} 正在加载模型权重或预填充上下文`;
        hint = '首次冷启动耗时取决于模型体积与磁盘读写带宽';
        progress = { mode: 'indeterminate', percent: 0 };
      } else if (sub === 'gguf_meta' && totalBytes <= 0) {
        title = '首次加载模型 · 解析权重结构';
        detail = '读取 GGUF 元数据、词表与 Metal 算子二进制缓存';
        hint = '首次加载需从磁盘读取权重，加载后将常驻内存，后续对话直接响应';
        progress = { mode: 'indeterminate', percent: 0 };
      } else if (totalBytes > 0) {
        const doneGiB = (doneBytes / (1024 ** 3)).toFixed(1);
        const totalGiB = (totalBytes / (1024 ** 3)).toFixed(1);
        const pct = Math.min(100, Math.max(1, Math.round((doneBytes / totalBytes) * 100)));
        const speed = formatThroughput(bps);
        title = ext ? '首次加载模型 · 外置盘顺序读取权重' : '首次加载模型 · 载入权重至统一内存';
        detail = `${doneGiB} / ${totalGiB} GiB${speed ? ` · ${speed}` : ''}`;
        progress = { mode: 'determinate', percent: pct };
        if (ext && elapsedNum >= 3000 && bps > 0 && bps < 150 * 1024 * 1024) {
          hint = '检测到低速 USB 接口，建议改插雷电 / USB 3.2 接口以提升首次加载速度';
          hintTone = 'warning';
        } else {
          hint = '首次加载完成后模型将常驻内存，后续对话无需重复读盘';
        }
      } else {
        title = ext ? '首次加载模型 · 外置盘顺序读取权重' : '首次加载模型权重至统一内存';
        detail = ext ? '正在从外置存储读取模型权重' : '正在从本机磁盘映射并载入模型权重';
        hint = '首次加载完成后模型将常驻内存，后续对话无需重复读盘';
        progress = { mode: 'indeterminate', percent: 0 };
      }
    } else if (phase === 'queued') {
      pillLabel = '排队等待';
      title = '正在等待上一条本机推理完成';
      detail = '本机 GPU 按序执行推理请求，完成后自动开始';
      progress = { mode: 'indeterminate', percent: 0 };
    } else if (phase === 'vision_encode') {
      pillLabel = '解析图片';
      title = '正在解析图片…';
      detail = '正在使用本机 Metal 视觉编码器提取图像特征';
      hint = '首次解析图片会自动按需装载视觉投影器，后续同图直接命中特征缓存';
    } else if (phase === 'prefill') {
      pillLabel = (isColdStage || elapsedNum >= 1800) ? '预填充' : '生成中';
      title = '正在预填充上下文';
      if (sub === 'ollama_prefill') {
        detail = '模型权重已驻留内存 · Ollama 正在计算上下文注意力';
        progress = { mode: isCard ? 'indeterminate' : 'none', percent: 0 };
      } else if (doneTokens > 0 && tokens > 0) {
        const pct = Math.min(100, Math.max(2, Math.round((doneTokens / tokens) * 100)));
        const cachePart = cachedTokens > 0 ? ` · 已复用前缀 ${formatIntComma(cachedTokens)}` : '';
        detail = `${formatIntComma(doneTokens)} / ${formatIntComma(tokens)} tokens${cachePart}`;
        progress = { mode: isCard ? 'determinate' : 'none', percent: isCard ? pct : 0 };
      } else if (tokens > 0) {
        const cachePart = cachedTokens > 0 ? ` · 已复用前缀 ${formatIntComma(cachedTokens)}` : '';
        detail = `共 ${formatIntComma(tokens)} tokens${cachePart}`;
        progress = { mode: isCard ? 'indeterminate' : 'none', percent: 0 };
      } else {
        detail = '模型已就绪 · 正在编码输入消息并计算首字';
        progress = { mode: isCard ? 'indeterminate' : 'none', percent: 0 };
      }
    } else if (phase === 'connecting') {
      pillLabel = elapsedNum >= 1800 ? '连接中' : '生成中';
      title = '正在连接模型服务';
      detail = provider ? `${provider} · 正在建立连接并发送消息` : '正在建立连接并发送消息';
      progress = { mode: isCard ? 'indeterminate' : 'none', percent: 0 };
    } else {
      pillLabel = (isColdStage || elapsedNum >= 2500) ? '等待响应' : '生成中';
      title = '正在等待模型响应';
      detail = provider ? `${provider} · 请求已送达，等待首字返回` : '';
      progress = { mode: isCard ? 'indeterminate' : 'none', percent: 0 };
    }

    // Only show the 3-step cold-start pipeline when an actual engine wake or model load occurred.
    let steps = null;
    if (isColdStage) {
      const s1 = (phase === 'waking' || phase === 'connecting' || phase === 'queued') ? 'active' : 'done';
      const s2 = phase === 'loading'
        ? 'active'
        : (phase === 'prefill' || phase === 'vision_encode' || sub === 'stream_open' ? 'done' : 'pending');
      const s3 = (phase === 'prefill' || phase === 'vision_encode' || sub === 'stream_open') ? 'active' : 'pending';
      steps = [
        { label: '连接引擎', state: s1 },
        { label: '加载模型', state: s2 },
        { label: phase === 'vision_encode' ? '解析图片' : '预填充上下文', state: s3 },
      ];
    }

    return {
      mode: isCard ? 'card' : 'inline',
      pillLabel,
      title,
      detail,
      hint,
      hintTone,
      elapsed,
      progress,
      steps,
    };
  }

  // Allow Node unit tests to import renderMarkdown, formatNativeStats, formatWaitingStage & describeWaitingStage cleanly without DOM globals
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { renderMarkdown, inlineMd, formatNativeStats, formatWaitingStage, describeWaitingStage };
    return;
  }

  // ---- Model & Formatting Helpers ----
  function isNativeAccountObj(a) {
    return Boolean(a && (a.preset_id === 'native-metal' || a.provider === 'ModelDock Native' || a.provider === 'Mako Native'));
  }
  function chatModels() {
    const list = activeRoutes().filter(r => account(r.account_id).protocol === 'openai');
    return list.sort((a, b) => {
      const na = isNativeAccountObj(account(a.account_id)) ? 0 : 1;
      const nb = isNativeAccountObj(account(b.account_id)) ? 0 : 1;
      return na - nb;
    });
  }
  function routeByAlias(alias) {
    return routes().find(r => r.alias === alias) || null;
  }
  function routeName(alias) {
    const r = routeByAlias(alias);
    return r ? (r.name || r.model) : (alias || '未选择模型');
  }
  function routeProviderLabel(alias) {
    const r = routeByAlias(alias);
    if (!r) return '';
    const a = account(r.account_id);
    return `${a.provider} / ${a.name}`;
  }
  function ensureSelectedModel() {
    const models = chatModels();
    if (!models.some(m => m.alias === Chat.selectedAlias)) {
      Chat.selectedAlias = models[0] ? models[0].alias : '';
    }
    return models;
  }
  function modelOptionsHtml(models) {
    if (!models.length) return '<option value="">暂无可用 OpenAI 模型</option>';
    const modelCounts = new Map();
    for (const m of models) {
      const id = String(m.model || '').toLowerCase();
      modelCounts.set(id, (modelCounts.get(id) || 0) + 1);
    }
    const groups = new Map();
    for (const m of models) {
      const a = account(m.account_id);
      const key = `${a.provider} / ${a.name}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(m);
    }
    return Array.from(groups, ([group, items]) =>
      `<optgroup label="${h(group)}">${items.map(m => {
        const a = account(m.account_id);
        const dup = (modelCounts.get(String(m.model || '').toLowerCase()) || 0) > 1;
        const engineTag = dup
          ? (isNativeAccountObj(a) ? ' · 本机 Metal' : (a.provider === 'Ollama' ? ' · Ollama' : ''))
          : '';
        const visTag = window.MakoNative?.routeVision?.(m) ? ' · 视觉' : '';
        return `<option value="${h(m.alias)}" ${m.alias === Chat.selectedAlias ? 'selected' : ''}>${h(m.name || m.model)}${engineTag}${visTag}</option>`;
      }).join('')}</optgroup>`
    ).join('');
  }
  function timeAgo(ms) {
    const diff = Date.now() - Number(ms || 0);
    if (diff < 60000) return '刚刚';
    if (diff < 3600000) return Math.floor(diff / 60000) + ' 分钟前';
    if (diff < 86400000) return Math.floor(diff / 3600000) + ' 小时前';
    if (diff < 172800000) return '昨天';
    return new Date(Number(ms)).toLocaleDateString('zh-CN', { month: 'numeric', day: 'numeric' });
  }
  function formatSeconds(ms) {
    if (!ms || ms < 200) return '';
    return (ms / 1000).toFixed(ms < 10000 ? 1 : 0) + 's';
  }
  function plainMessageText(content) {
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) {
      return content.filter(p => p.type === 'text').map(p => p.text || '').join('\n');
    }
    return '';
  }

  // ---- View & Partial HTML Builders ----
  function chatListHtml() {
    if (Chat.loadingList && !Chat.chats.length) {
      return '<div class="chat-list-empty"><span>正在读取对话…</span></div>';
    }
    const q = Chat.search.trim().toLowerCase();
    const list = q
      ? Chat.chats.filter(c =>
          (c.title || '').toLowerCase().includes(q) ||
          routeName(c.model_alias).toLowerCase().includes(q) ||
          routeProviderLabel(c.model_alias).toLowerCase().includes(q)
        )
      : Chat.chats;
    if (!Chat.chats.length) {
      return `<div class="chat-list-empty">${icon('chat')}<strong>还没有对话</strong><span>在右侧输入消息即可开始</span></div>`;
    }
    if (!list.length) {
      return `<div class="chat-list-empty">${icon('search')}<span>没有匹配的对话</span></div>`;
    }
    return list.map(c => {
      const current = c.id === Chat.currentId;
      const deleting = Chat.pendingDelete === c.id;
      return `<div class="chat-item ${current ? 'current' : ''} ${deleting ? 'is-deleting' : ''}" data-chat-id="${h(c.id)}">
        <button type="button" class="chat-item-main" data-chat-action="open-chat" data-id="${h(c.id)}" ${current ? 'aria-current="true"' : ''}>
          <div class="chat-item-title">${h(c.title || '新对话')}</div>
          <div class="chat-item-meta"><span>${h(routeName(c.model_alias))}</span><span>${timeAgo(c.updated_at)}</span></div>
        </button>
        <div class="chat-item-actions">
          ${deleting
            ? `<button type="button" class="chat-item-confirm" data-chat-action="del-chat" data-id="${h(c.id)}" aria-label="确认删除 ${h(c.title)}">确认删除</button>
               <button type="button" class="chat-item-cancel" data-chat-action="cancel-del" aria-label="取消删除">${icon('x')}</button>`
            : `<button type="button" class="chat-item-act" data-chat-action="del-chat" data-id="${h(c.id)}" title="删除对话" aria-label="删除对话 ${h(c.title)}">${icon('trash')}</button>`
          }
        </div>
      </div>`;
    }).join('');
  }

  function heroHtml(models) {
    if (!models.length) {
      const hasAnthropic = activeRoutes().some(r => account(r.account_id).protocol === 'anthropic');
      const hasAccounts = accounts().length > 0;
      return `<div class="chat-hero">
        <div class="chat-hero-icon">${icon('layers')}</div>
        <h3>${hasAnthropic ? '当前暂无 OpenAI 兼容模型' : hasAccounts ? '先从连接里添加一个模型' : '先连接你的第一个模型服务'}</h3>
        <p>${hasAnthropic
          ? '内置对话目前支持 OpenAI 兼容协议的模型路由。你可以前往模型库启用或添加一个 OpenAI 兼容模型。'
          : '配置好厂商连接与模型后，即可在这里直接测试对话、查看思考过程并发送图片。'}</p>
        <div class="chat-hero-actions">
          ${hasAccounts
            ? `<button type="button" class="button primary" data-chat-action="goto-models">${icon('layers')}前往模型库</button>`
            : `<button type="button" class="button primary" data-chat-action="goto-add-account">${icon('plus')}添加厂商连接</button>`}
          <button type="button" class="button" data-chat-action="goto-accounts">${icon('box')}查看厂商连接</button>
        </div>
      </div>`;
    }
    const currentModel = routeName(Chat.selectedAlias);
    const provider = routeProviderLabel(Chat.selectedAlias);
    const starters = [
      { label: '测试代码与 Markdown', prompt: '请用 Go 写一个带超时的 HTTP 请求示例，并用表格对比常见超时参数的含义。' },
      { label: '测试多步推理', prompt: '请分步骤分析：在本地桌面工具里做 SSE 流式聊天，有哪些容易踩坑的边界情况？' },
      { label: '润色与总结', prompt: '帮我把下面这段产品更新说明改写得更简洁专业：\n' },
    ];
    return `<div class="chat-hero">
      <div class="chat-hero-icon">${icon('chat')}</div>
      <h3>${Chat.currentId ? '开始这个话题' : '和你的本机路由模型对话'}</h3>
      <p>当前模型：<strong>${h(currentModel)}</strong>${provider ? ` <span class="chat-hero-provider">(${h(provider)})</span>` : ''}</p>
      <div class="chat-hero-caps">
        <span>流式输出</span><span>思考过程折叠</span><span>粘贴 / 拖入图片</span><span>本机保存</span>
      </div>
      <div class="chat-starters">
        ${starters.map(s => `<button type="button" class="chat-starter" data-chat-action="fill-prompt" data-prompt="${h(s.prompt)}">${h(s.label)}</button>`).join('')}
      </div>
      <p class="chat-hero-tip">点击快捷模板仅填入输入框，不会自动发送。</p>
    </div>`;
  }

  function reasoningSummaryLabel(m) {
    if (m.streaming && !m.content) {
      const elapsed = Chat.reasonStartAt ? formatSeconds(Date.now() - Chat.reasonStartAt) : '';
      return `正在思考${elapsed ? ' · ' + elapsed : ''}…`;
    }
    const dur = m.reasonDurationMs || (m.streaming ? Chat.reasonDurationMs : 0);
    const secs = formatSeconds(dur);
    return secs ? `已思考 ${secs}` : '思考过程';
  }

  function streamPillLabel(m) {
    if (m.content) return '生成中';
    if (m.reasoning) return '思考中';
    const elapsed = Chat.streamStartAt ? Date.now() - Chat.streamStartAt : 0;
    return describeWaitingStage(m.stage, m.stageTokens, elapsed, m.stageMeta).pillLabel;
  }

  function stageStepsHtml(steps) {
    if (!Array.isArray(steps) || !steps.length) return '';
    return steps.map((s, idx) => {
      const marker = s.state === 'done' ? '✓' : (s.state === 'active' ? '●' : String(idx + 1));
      return `<span class="chat-stage-step is-${s.state}"><span class="chat-stage-step-dot" aria-hidden="true">${marker}</span><span>${h(s.label)}</span></span>`;
    }).join('<span class="chat-stage-sep" aria-hidden="true">›</span>');
  }

  function waitingCardMetaText(info) {
    const parts = [];
    if (info.progress.mode === 'determinate') parts.push(`${info.progress.percent}%`);
    if (info.elapsed) parts.push(info.elapsed);
    return parts.join(' · ');
  }

  function waitingHtml(m) {
    const elapsed = Chat.streamStartAt ? Date.now() - Chat.streamStartAt : 0;
    const info = describeWaitingStage(m.stage, m.stageTokens, elapsed, m.stageMeta);
    if (info.mode === 'inline') {
      const waitText = formatWaitingStage(m.stage, m.stageTokens, elapsed, m.stageMeta);
      return `<div class="chat-waiting"><div class="chat-typing"><span></span><span></span><span></span></div><span id="chat-stream-wait-label">${h(waitText)}</span></div>`;
    }
    const metaText = waitingCardMetaText(info);
    const barHtml = info.progress.mode === 'determinate'
      ? `<progress class="chat-stage-progress" id="chat-stage-progress" max="100" value="${info.progress.percent}"></progress>`
      : `<div class="chat-stage-bar is-indeterminate" id="chat-stage-bar" role="progressbar" aria-valuemin="0" aria-valuemax="100"><div class="chat-stage-bar-fill"></div></div>`;
    return `<div class="chat-stage-card" id="chat-stage-card" data-progress-mode="${info.progress.mode}">
      ${info.steps ? `<div class="chat-stage-steps" id="chat-stage-steps">${stageStepsHtml(info.steps)}</div>` : '<div class="chat-stage-steps" id="chat-stage-steps" hidden></div>'}
      <div class="chat-stage-head">
        <span class="chat-stage-title" id="chat-stage-title">${h(info.title)}</span>
        <span class="chat-stage-meta mono" id="chat-stage-meta">${h(metaText)}</span>
      </div>
      ${barHtml}
      <div class="chat-stage-detail mono" id="chat-stage-detail"${info.detail ? '' : ' hidden'}>${h(info.detail)}</div>
      <div class="chat-stage-hint${info.hintTone === 'warning' ? ' is-warning' : ''}" id="chat-stage-hint"${info.hint ? '' : ' hidden'}>${h(info.hint)}</div>
    </div>`;
  }

  function patchWaitingDOM(m) {
    const pill = $('chat-stream-pill');
    if (pill) pill.textContent = streamPillLabel(m);
    if (m.content || m.reasoning) return;
    const body = $('chat-stream-body');
    if (!body) return;
    const elapsed = Chat.streamStartAt ? Date.now() - Chat.streamStartAt : 0;
    const info = describeWaitingStage(m.stage, m.stageTokens, elapsed, m.stageMeta);
    if (info.mode === 'inline') {
      const waitEl = $('chat-stream-wait-label');
      const waitText = formatWaitingStage(m.stage, m.stageTokens, elapsed, m.stageMeta);
      if (waitEl) {
        waitEl.textContent = waitText;
      } else {
        body.innerHTML = waitingHtml(m);
      }
      return;
    }
    const card = $('chat-stage-card');
    if (!card || card.dataset.progressMode !== info.progress.mode) {
      body.innerHTML = waitingHtml(m);
      return;
    }
    const stepsEl = $('chat-stage-steps');
    if (stepsEl) {
      if (info.steps) {
        stepsEl.hidden = false;
        const nextSteps = stageStepsHtml(info.steps);
        if (stepsEl.innerHTML !== nextSteps) stepsEl.innerHTML = nextSteps;
      } else {
        stepsEl.hidden = true;
      }
    }
    const titleEl = $('chat-stage-title');
    if (titleEl && titleEl.textContent !== info.title) titleEl.textContent = info.title;
    const metaEl = $('chat-stage-meta');
    const metaText = waitingCardMetaText(info);
    if (metaEl && metaEl.textContent !== metaText) metaEl.textContent = metaText;
    const progEl = $('chat-stage-progress');
    if (info.progress.mode === 'determinate' && progEl) {
      progEl.value = info.progress.percent;
    }
    const detailEl = $('chat-stage-detail');
    if (detailEl) {
      detailEl.hidden = !info.detail;
      if (detailEl.textContent !== info.detail) detailEl.textContent = info.detail;
    }
    const hintEl = $('chat-stage-hint');
    if (hintEl) {
      hintEl.hidden = !info.hint;
      hintEl.classList.toggle('is-warning', info.hintTone === 'warning');
      if (hintEl.textContent !== info.hint) hintEl.textContent = info.hint;
    }
  }

  function bubbleHtml(m, index, isLast) {
    if (m.role === 'user') {
      const images = [];
      const texts = [];
      if (typeof m.content === 'string') {
        if (m.content) texts.push(m.content);
      } else if (Array.isArray(m.content)) {
        for (const p of m.content) {
          if (p.type === 'image_url' && p.image_url?.url) images.push(p.image_url.url);
          else if (p.type === 'text' && p.text) texts.push(p.text);
        }
      }
      const imgHtml = images.length
        ? `<div class="chat-user-images ${images.length > 1 ? 'multi' : ''}">${images.map((url, idx) =>
            `<button type="button" class="chat-img-btn" data-chat-action="preview-image" data-src="${h(url)}" aria-label="查看大图 ${idx + 1}"><img class="chat-image" src="${h(url)}" alt="用户发送的图片 ${idx + 1}"></button>`
          ).join('')}</div>`
        : '';
      const textHtml = texts.length
        ? `<div class="chat-user-text">${texts.map(t => `<p>${h(t).replace(/\n/g, '<br>')}</p>`).join('')}</div>`
        : '';
      const hasText = texts.join('').trim().length > 0;
      return `<div class="chat-row user" data-msg-index="${index}">
        <div class="chat-msg-col user">
          <div class="chat-bubble user">${imgHtml}${textHtml}</div>
          ${hasText ? `<div class="chat-msg-actions user"><button type="button" class="chat-act-btn" data-chat-action="copy-msg" data-index="${index}" title="复制消息">${icon('copy')}<span>复制</span></button></div>` : ''}
        </div>
      </div>`;
    }

    const modelLabel = routeName(Chat.selectedAlias);
    if (m.error) {
      return `<div class="chat-row assistant" data-msg-index="${index}">
        <div class="chat-msg-col assistant">
          <div class="chat-assistant-head"><span class="chat-assistant-badge">${icon('spark')}</span><span>${h(modelLabel)}</span></div>
          <div class="chat-error-card" role="alert">
            <div class="chat-error-body"><strong>请求失败</strong><p>${h(m.error)}</p></div>
            ${isLast ? `<div class="chat-error-actions"><button type="button" class="button small" data-chat-action="retry-msg">${icon('retry')}重试</button></div>` : ''}
          </div>
        </div>
      </div>`;
    }

    const thinkingNow = Boolean(m.streaming && m.reasoning && !m.content);
    const reasonOpen = m.streaming ? !Chat.reasoningCollapsedAuto : false;
    const reasoningHtml = m.reasoning
      ? `<details class="chat-reasoning ${thinkingNow ? 'thinking' : ''}" ${m.streaming ? 'id="chat-stream-reasoning-wrap"' : ''} ${reasonOpen ? 'open' : ''}>
          <summary><span class="chat-reasoning-dot"></span><span ${m.streaming ? 'id="chat-stream-reasoning-label"' : ''}>${h(reasoningSummaryLabel(m))}</span>${icon('chevronDown')}</summary>
          <div class="chat-reasoning-body" ${m.streaming ? 'id="chat-stream-reasoning"' : ''}>${h(m.reasoning)}</div>
        </details>`
      : '';

    if (m.streaming) {
      let bodyInner = '';
      if (!m.content && !m.reasoning) {
        bodyInner = waitingHtml(m);
      } else if (m.content) {
        bodyInner = renderMarkdown(m.content) + '<span class="chat-caret" aria-hidden="true"></span>';
      }
      return `<div class="chat-row assistant is-streaming" data-msg-index="${index}" id="chat-stream-row">
        <div class="chat-msg-col assistant">
          <div class="chat-assistant-head"><span class="chat-assistant-badge streaming">${icon('spark')}</span><span>${h(modelLabel)}</span><span class="chat-stream-pill" id="chat-stream-pill">${h(streamPillLabel(m))}</span></div>
          <div class="chat-bubble assistant">
            <div id="chat-stream-reasoning-slot">${reasoningHtml}</div>
            <div class="chat-body" id="chat-stream-body">${bodyInner}</div>
          </div>
        </div>
      </div>`;
    }

    const nativePillText = formatNativeStats(m.nativeStats);
    const nativePillHtml = nativePillText
      ? `<span class="chat-native-pill mono" title="本机原生 Metal 推理指标">${h(nativePillText)}</span>`
      : '';
    const extIoWaitMs = Number(m.nativeStats?.external_io_wait_ms) || 0;
    const totalTurnMs = (Number(m.nativeStats?.ttft_ms) || 0) + (Number(m.nativeStats?.decode_ms) || 0);
    const ioHintHtml = extIoWaitMs >= 5000 && (!totalTurnMs || extIoWaitMs >= 0.4 * totalTurnMs)
      ? `<div class="chat-io-hint">外置盘动态换页等待 ${(extIoWaitMs / 1000).toFixed(1)}s · 内存占用较高时可在顶部切换「Soft-MoE 16G」免读盘提速</div>`
      : '';

    const emptyNote = m.truncated
      ? '<p class="chat-muted-note">（思考过程已达输出长度上限，未生成正文；可点击「重新生成」或切换为下方「快答」后重试）</p>'
      : (m.aborted
        ? '<p class="chat-muted-note">（已在思考阶段停止生成）</p>'
        : '<p class="chat-muted-note">（仅返回了思考内容）</p>');

    return `<div class="chat-row assistant" data-msg-index="${index}">
      <div class="chat-msg-col assistant">
        <div class="chat-assistant-head"><span class="chat-assistant-badge">${icon('spark')}</span><span>${h(modelLabel)}</span>${m.aborted ? '<span class="chat-aborted-pill">已停止</span>' : ''}</div>
        <div class="chat-bubble assistant">${reasoningHtml}<div class="chat-body">${m.content ? renderMarkdown(m.content) : emptyNote}</div></div>
        <div class="chat-msg-footer">
          <div class="chat-msg-actions assistant">
            <button type="button" class="chat-act-btn" data-chat-action="copy-msg" data-index="${index}" title="复制 Markdown 原文">${icon('copy')}<span>复制</span></button>
            ${isLast ? `<button type="button" class="chat-act-btn" data-chat-action="regen-msg" title="使用当前模型重新生成">${icon('retry')}<span>重新生成</span></button>` : ''}
          </div>
          ${nativePillHtml}
        </div>
        ${ioHintHtml}
      </div>
    </div>`;
  }

  function messagesHtml() {
    const models = ensureSelectedModel();
    if (Chat.loadingMessages) {
      return '<div class="chat-hero"><div class="chat-waiting"><div class="chat-typing"><span></span><span></span><span></span></div><span>正在加载历史消息…</span></div></div>';
    }
    if (!Chat.messages.length) return heroHtml(models);
    return Chat.messages.map((m, i) => bubbleHtml(m, i, i === Chat.messages.length - 1)).join('');
  }

  function attachmentsHtml() {
    if (!Chat.images.length) return '';
    const warning = window.MakoNative?.routeVision?.(routeByAlias(Chat.selectedAlias)) === false
      ? '<span class="chat-native-pill" role="status">当前模型仅支持文本，请切换到视觉模型</span>' : '';
    return warning + Chat.images.map((d, i) =>
      `<div class="chat-thumb">
        <button type="button" class="chat-thumb-preview" data-chat-action="preview-image" data-src="${h(d)}" aria-label="预览图片 ${i + 1}">
          <img src="${d}" alt="待发送图片 ${i + 1}">
        </button>
        <button type="button" class="chat-thumb-rm" data-chat-action="remove-image" data-index="${i}" title="移除图片" aria-label="移除图片 ${i + 1}">${icon('x')}</button>
      </div>`
    ).join('');
  }

  function composerActionHtml() {
    const models = chatModels();
    if (Chat.streaming) {
      return `<button type="button" class="button chat-stop-btn" data-chat-action="stop" title="停止生成（Esc）" aria-label="停止生成">${icon('stop')}<span>停止</span></button>`;
    }
    const canSend = models.length > 0 && (Chat.draft.trim().length > 0 || Chat.images.length > 0);
    return `<button type="button" class="button primary chat-send-btn" data-chat-action="send" title="发送消息（Enter）" aria-label="发送消息" ${canSend ? '' : 'disabled'}>${icon('send')}<span>发送</span></button>`;
  }

  function headerTitleHtml() {
    const conv = Chat.chats.find(c => c.id === Chat.currentId);
    if (conv && Chat.renamingId === conv.id) {
      return `<form class="chat-rename-form" id="chat-rename-form"><input id="chat-rename-input" type="text" value="${h(conv.title)}" maxlength="80" aria-label="对话标题"><button type="submit" class="button small primary">确定</button><button type="button" class="button small ghost" data-chat-action="cancel-rename">取消</button></form>`;
    }
    const title = conv ? (conv.title || '新对话') : '新对话';
    const meta = conv
      ? `${routeName(conv.model_alias)} · 更新于 ${timeAgo(conv.updated_at)}`
      : (Chat.selectedAlias ? `${routeProviderLabel(Chat.selectedAlias)} · 发送第一条消息自动保存` : '选择或添加 OpenAI 兼容模型');
    return `<div class="chat-title-row">
      <strong id="chat-conv-title" ${conv ? 'data-chat-dblclick="rename" title="双击重命名对话"' : ''}>${h(title)}</strong>
      ${conv ? `<button type="button" class="icon-button chat-rename-btn" data-chat-action="start-rename" title="重命名对话" aria-label="重命名对话">${icon('edit')}</button>` : ''}
    </div>
    <small id="chat-conv-meta">${h(meta)}</small>`;
  }

  // ---- Surgical DOM Updaters (preserve input focus, IME, and scroll) ----
  function updateChatListDOM() {
    const list = $('chat-list');
    if (list) list.innerHTML = chatListHtml();
    const count = $('chat-count');
    if (count) count.textContent = Chat.chats.length ? `${Chat.chats.length} 个会话` : '';
  }

  function updateChatHeaderDOM() {
    const models = ensureSelectedModel();
    const titleWrap = $('chat-title-wrap');
    if (titleWrap) titleWrap.innerHTML = headerTitleHtml();
    const select = $('chat-model');
    if (select) {
      select.innerHTML = modelOptionsHtml(models);
      select.value = Chat.selectedAlias;
      select.disabled = Chat.streaming || !models.length;
    }
    const nativeSlot = $('chat-native-slot');
    if (nativeSlot && window.MakoNative?.chatPillHtml) {
      nativeSlot.innerHTML = window.MakoNative.chatPillHtml(Chat.streaming);
    }
    const toggle = document.querySelector('.chat-side-toggle');
    if (toggle) toggle.setAttribute('aria-expanded', String(Chat.sidebarOpen));
  }

  function updateThreadDOM(scrollToBottom = false) {
    const thread = $('chat-thread');
    if (thread) thread.innerHTML = messagesHtml();
    if (scrollToBottom) {
      Chat.pinnedToBottom = true;
      chatScroll(true);
    }
    updateScrollButton();
  }

  function updateAttachmentsDOM() {
    const box = $('chat-attachments');
    if (box) {
      box.hidden = !Chat.images.length;
      box.innerHTML = attachmentsHtml();
    }
    const lbl = $('chat-attach-label');
    if (lbl) lbl.textContent = Chat.images.length ? `图片 ${Chat.images.length}/4` : '图片';
    updateComposerActionDOM();
  }

  function updateComposerActionDOM() {
    const models = ensureSelectedModel();
    const slot = $('chat-composer-action');
    if (slot) {
      const wantMode = Chat.streaming ? 'stop' : 'send';
      const existing = slot.firstElementChild;
      if (existing && existing.dataset.chatAction === wantMode) {
        if (wantMode === 'send') {
          existing.disabled = !(models.length > 0 && (Chat.draft.trim().length > 0 || Chat.images.length > 0));
        }
      } else {
        slot.innerHTML = composerActionHtml();
      }
    }
    const input = $('chat-input');
    if (input) {
      input.disabled = !models.length;
      input.placeholder = models.length
        ? '输入消息，或粘贴 / 拖入图片…'
        : '请先在模型库添加 OpenAI 兼容模型';
    }
    const attach = document.querySelector('[data-chat-action="attach"]');
    if (attach) attach.disabled = !models.length || Chat.streaming || Chat.images.length >= 4;
    const thinkBtn = $('chat-think-btn');
    if (thinkBtn) {
      const tmeta = thinkingModeMeta(Chat.thinkingMode);
      thinkBtn.disabled = !models.length || Chat.streaming;
      thinkBtn.classList.toggle('is-active', tmeta.active);
      thinkBtn.setAttribute('aria-pressed', String(tmeta.active));
      thinkBtn.title = tmeta.title;
      const lbl = $('chat-think-label');
      if (lbl) lbl.textContent = tmeta.label;
    }
  }

  function syncDraftToInput() {
    const input = $('chat-input');
    if (!input) return;
    input.value = Chat.draft;
    chatAutosize(input);
    updateComposerActionDOM();
  }

  // ---- Scroll Handling ----
  function isNearBottom(el) {
    return el.scrollHeight - el.scrollTop - el.clientHeight < 96;
  }
  function updateScrollButton() {
    const el = $('chat-scroll');
    const btn = $('chat-scroll-bottom');
    if (!el || !btn) return;
    const overflow = el.scrollHeight - el.clientHeight > 80;
    btn.hidden = !overflow || isNearBottom(el);
  }
  function chatScroll(force) {
    const el = $('chat-scroll');
    if (!el) return;
    if (force || Chat.pinnedToBottom) {
      el.scrollTop = el.scrollHeight;
    }
    updateScrollButton();
  }
  function chatAutosize(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(Math.max(el.scrollHeight, 44), 180) + 'px';
  }

  // ---- Image Lightbox ----
  function openLightbox(src) {
    let dlg = $('chat-lightbox');
    if (!dlg) {
      dlg = document.createElement('dialog');
      dlg.id = 'chat-lightbox';
      dlg.className = 'chat-lightbox';
      dlg.setAttribute('aria-label', '图片预览');
      dlg.innerHTML = `<div class="chat-lightbox-inner"><img id="chat-lightbox-img" alt="图片大图预览"><button type="button" class="icon-button chat-lightbox-close" aria-label="关闭预览">${icon('x')}</button></div>`;
      dlg.addEventListener('click', e => {
        if (e.target === dlg || e.target.closest('.chat-lightbox-close')) dlg.close();
      });
      document.body.appendChild(dlg);
    }
    const img = $('chat-lightbox-img');
    if (img) img.src = src;
    if (!dlg.open) dlg.showModal();
  }

  // ---- Conversation CRUD ----
  async function chatRefresh(openFirst = true) {
    Chat.loadingList = true;
    updateChatListDOM();
    try {
      const data = await api('chats');
      Chat.chats = data.chats || [];
      Chat.loadingList = false;
      updateChatListDOM();
      if (openFirst && !Chat.currentId && !Chat.images.length && Chat.chats.length) {
        await chatOpen(Chat.chats[0].id);
      } else {
        updateChatHeaderDOM();
      }
    } catch (e) {
      Chat.loadingList = false;
      updateChatListDOM();
      toast(e.message);
    }
  }

  async function chatRefreshListOnly() {
    try {
      const data = await api('chats');
      Chat.chats = data.chats || [];
      updateChatListDOM();
      updateChatHeaderDOM();
    } catch { /* best-effort */ }
  }

  async function chatOpen(id) {
    if (Chat.streaming) { toast('请先停止正在生成的回复'); return; }
    Chat.drafts.set(Chat.currentId || '', Chat.draft);
    Chat.renamingId = null;
    Chat.pendingDelete = null;
    Chat.currentId = id;
    Chat.loadingMessages = true;
    Chat.images = [];
    const meta = Chat.chats.find(c => c.id === id);
    if (meta && chatModels().some(m => m.alias === meta.model_alias)) {
      Chat.selectedAlias = meta.model_alias;
    }
    updateChatListDOM();
    updateChatHeaderDOM();
    updateThreadDOM(false);
    updateAttachmentsDOM();
    try {
      const data = await api('chats/' + id + '/messages');
      if (Chat.currentId !== id) return; // user switched again while loading
      Chat.messages = (data.messages || []).map(m => ({
        role: m.role,
        content: m.content ?? '',
        reasoning: m.reasoning || '',
      }));
      Chat.draft = Chat.drafts.get(id) || '';
    } catch (e) {
      toast(e.message);
      Chat.messages = [];
    } finally {
      if (Chat.currentId === id) {
        Chat.loadingMessages = false;
        updateThreadDOM(true);
        syncDraftToInput();
        const input = $('chat-input');
        if (input) input.focus();
      }
    }
  }

  function chatStartNew(preferredAlias = '') {
    if (Chat.streaming) { toast('请先停止正在生成的回复'); return; }
    Chat.drafts.set(Chat.currentId || '', Chat.draft);
    Chat.currentId = null;
    Chat.renamingId = null;
    Chat.pendingDelete = null;
    Chat.messages = [];
    Chat.images = [];
    Chat.draft = Chat.drafts.get('') || '';
    if (preferredAlias && chatModels().some(m => m.alias === preferredAlias)) {
      Chat.selectedAlias = preferredAlias;
    }
    updateChatListDOM();
    updateChatHeaderDOM();
    updateThreadDOM(true);
    updateAttachmentsDOM();
    syncDraftToInput();
    const input = $('chat-input');
    if (input) input.focus();
  }

  async function chatDelete(id) {
    if (Chat.streaming && Chat.currentId === id) {
      toast('请先停止正在生成的回复');
      return;
    }
    if (Chat.pendingDelete === id) {
      clearTimeout(Chat.pendingTimer);
      Chat.pendingDelete = null;
      try {
        await api('chats/' + id, 'DELETE');
        Chat.chats = Chat.chats.filter(c => c.id !== id);
        Chat.drafts.delete(id);
        if (Chat.currentId === id) {
          Chat.currentId = null;
          Chat.messages = [];
          Chat.draft = '';
          Chat.images = [];
          updateThreadDOM(true);
          updateAttachmentsDOM();
          syncDraftToInput();
        }
        updateChatListDOM();
        updateChatHeaderDOM();
        toast('对话已删除');
      } catch (e) { toast(e.message); }
    } else {
      Chat.pendingDelete = id;
      updateChatListDOM();
      clearTimeout(Chat.pendingTimer);
      Chat.pendingTimer = setTimeout(() => {
        if (Chat.pendingDelete === id) {
          Chat.pendingDelete = null;
          updateChatListDOM();
        }
      }, 3200);
    }
  }

  function startRename() {
    if (!Chat.currentId || Chat.streaming) return;
    Chat.renamingId = Chat.currentId;
    updateChatHeaderDOM();
    const inp = $('chat-rename-input');
    if (inp) { inp.focus(); inp.select(); }
  }

  function cancelRename() {
    Chat.renamingId = null;
    updateChatHeaderDOM();
  }

  async function commitRename(newTitle) {
    const id = Chat.renamingId;
    if (!id) return;
    const trimmed = newTitle.trim();
    if (!trimmed) { cancelRename(); return; }
    Chat.renamingId = null;
    try {
      const updated = await api('chats/' + id, 'PATCH', { title: trimmed });
      const conv = Chat.chats.find(c => c.id === id);
      if (conv) conv.title = updated.title;
      updateChatListDOM();
      updateChatHeaderDOM();
      toast('标题已更新');
    } catch (e) {
      toast(e.message);
      updateChatHeaderDOM();
    }
  }

  async function handleModelChange(alias) {
    Chat.selectedAlias = alias;
    if (Chat.images.length) updateAttachmentsDOM();
    if (Chat.currentId) {
      const conv = Chat.chats.find(c => c.id === Chat.currentId);
      if (conv) conv.model_alias = alias;
      updateChatListDOM();
      updateChatHeaderDOM();
      try {
        await api('chats/' + Chat.currentId, 'PATCH', { alias });
      } catch { /* non-fatal; next send also updates alias */ }
    } else {
      updateChatHeaderDOM();
      if (!Chat.messages.length) updateThreadDOM(false);
    }
  }

  // ---- Images ----
  async function shrinkImage(file) {
    const url = URL.createObjectURL(file);
    try {
      const img = await new Promise((resolve, reject) => {
        const i = new Image();
        i.onload = () => resolve(i);
        i.onerror = reject;
        i.src = url;
      });
      const max = 2048;
      if (img.width <= max && img.height <= max && file.size <= 2500 * 1024) {
        return await new Promise((resolve, reject) => {
          const r = new FileReader();
          r.onload = () => resolve(r.result);
          r.onerror = reject;
          r.readAsDataURL(file);
        });
      }
      const scale = Math.min(max / img.width, max / img.height, 1);
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);
      const ctx = canvas.getContext('2d');
      const preferLossless = file.type === 'image/png' || file.type === 'image/webp' || file.type === 'image/gif';
      if (preferLossless) {
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        const pngUrl = canvas.toDataURL('image/png');
        if (pngUrl.length <= Math.floor(4 * 1024 * 1024 * 4 / 3) + 64) return pngUrl;
      }
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      return canvas.toDataURL('image/jpeg', 0.90);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  const maxImageBytes = 20 * 1024 * 1024;

  function validImageURL(url) {
    if (typeof url !== 'string' || !/^data:image\/[a-z0-9.+-]+;base64,/i.test(url)) return false;
    const start = url.indexOf(',') + 1;
    const length = url.length - start;
    const padding = url.endsWith('==') ? 2 : url.endsWith('=') ? 1 : 0;
    return length > 0 && length % 4 === 0 && length * 3 / 4 - padding <= maxImageBytes
      && !/[^A-Za-z0-9+/]/.test(url.slice(start, url.length - padding));
  }

  function addImageDataURLs(urls) {
    if (!Array.isArray(urls)) return;
    const before = Chat.images.length;
    for (const url of urls) {
      if (Chat.images.length >= 4) { toast('单条消息最多发送 4 张图片'); break; }
      if (!validImageURL(url)) { toast('图片格式不正确或超过 20 MiB'); continue; }
      Chat.images.push(url);
    }
    if (Chat.images.length > before) {
      updateAttachmentsDOM();
      $('chat-input')?.focus();
    }
  }

  window.MakoEmbed ??= {};
  window.MakoEmbed.addImages = addImageDataURLs;

  async function chatAddImages(files) {
    const draft = Chat.images;
    const list = [...files];
    const images = list.filter(f => f.type?.startsWith('image/'));
    if (!images.length && list.length) toast('目前仅支持图片文件');
    const room = 4 - draft.length;
    if (images.length > room) toast('单条消息最多发送 4 张图片');
    const urls = [];
    for (const file of images.slice(0, room)) {
      if (file.size > maxImageBytes) { toast('每张图片不能超过 20 MiB'); continue; }
      try { urls.push(await shrinkImage(file)); }
      catch { toast('图片读取失败'); }
    }
    if (draft === Chat.images) addImageDataURLs(urls);
  }

  // ---- Streaming Paint Pipeline (surgical, never touches #chat-input) ----
  let chatPaintTimer = 0;
  function chatSchedulePaint() {
    if (chatPaintTimer) return;
    const last = Chat.messages[Chat.messages.length - 1];
    const size = last ? (last.content.length + last.reasoning.length) : 0;
    const delay = size > 16000 ? 500 : size > 4000 ? 220 : 80;
    chatPaintTimer = setTimeout(() => { chatPaintTimer = 0; chatPaintStream(); }, delay);
  }

  function chatPaintStream() {
    const last = Chat.messages[Chat.messages.length - 1];
    if (!last || last.role !== 'assistant' || !last.streaming) return;

    // 1. Update reasoning block surgically
    if (last.reasoning) {
      const slot = $('chat-stream-reasoning-slot');
      let wrap = $('chat-stream-reasoning-wrap');
      if (slot && !wrap) {
        slot.innerHTML = `<details class="chat-reasoning thinking" id="chat-stream-reasoning-wrap" open>
          <summary><span class="chat-reasoning-dot"></span><span id="chat-stream-reasoning-label">正在思考…</span>${icon('chevronDown')}</summary>
          <div class="chat-reasoning-body" id="chat-stream-reasoning"></div>
        </details>`;
        wrap = $('chat-stream-reasoning-wrap');
      }
      const rBody = $('chat-stream-reasoning');
      if (rBody) {
        const stick = rBody.scrollHeight - rBody.scrollTop - rBody.clientHeight < 48;
        rBody.textContent = last.reasoning;
        if (stick) rBody.scrollTop = rBody.scrollHeight;
      }
      const rLabel = $('chat-stream-reasoning-label');
      if (rLabel) rLabel.textContent = reasoningSummaryLabel(last);
      if (wrap) {
        const thinkingNow = !last.content;
        wrap.classList.toggle('thinking', thinkingNow);
        // Smoothly auto-collapse reasoning once final answer begins, unless user manually toggled it
        if (!thinkingNow && !Chat.reasoningCollapsedAuto && !Chat.reasoningToggledByUser) {
          Chat.reasoningCollapsedAuto = true;
          wrap.open = false;
        }
      }
    }

    // 2. Update answer body & header pill surgically
    const pill = $('chat-stream-pill');
    if (pill) pill.textContent = streamPillLabel(last);
    const body = $('chat-stream-body');
    if (body) {
      if (last.content) {
        body.innerHTML = renderMarkdown(last.content) + '<span class="chat-caret" aria-hidden="true"></span>';
      } else if (last.reasoning) {
        body.innerHTML = '';
      } else {
        patchWaitingDOM(last);
      }
    }

    chatScroll(false);
  }

  function appendStream(target, text) {
    const last = Chat.messages[Chat.messages.length - 1];
    if (!last || last.role !== 'assistant') return;
    if (target === 'reason') {
      if (!Chat.reasonStartAt) Chat.reasonStartAt = Date.now();
      last.reasoning += text;
    } else {
      if (Chat.reasonStartAt && !Chat.reasonDurationMs) {
        Chat.reasonDurationMs = Date.now() - Chat.reasonStartAt;
        last.reasonDurationMs = Chat.reasonDurationMs;
      }
      last.content += text;
    }
    chatSchedulePaint();
  }

  // ---- Core Send / Retry / Regenerate ----
  async function runStream({ retry = false, regenerate = false } = {}) {
    // Always start neutral (inline dots); only show the cold-load card when backend
    // telemetry (/api/chat/stage or SSE x_mako_stage) confirms waking or loading.
    const assistant = {
      role: 'assistant',
      content: '',
      reasoning: '',
      streaming: true,
      stage: '',
      stageTokens: 0,
      stageMeta: null,
    };
    Chat.messages.push(assistant);
    Chat.streaming = true;
    Chat.abort = new AbortController();
    Chat.streamStartAt = Date.now();
    Chat.reasonStartAt = 0;
    Chat.reasonDurationMs = 0;
    Chat.reasoningToggledByUser = false;
    Chat.reasoningCollapsedAuto = false;
    Chat.pinnedToBottom = true;

    updateChatHeaderDOM();
    updateThreadDOM(true);
    updateComposerActionDOM();

    const history = Chat.messages
      .filter(m => !m.streaming && !m.error && !(m.role === 'assistant' && !String(plainMessageText(m.content)).trim()))
      .map(m => {
        const wire = { role: m.role, content: m.content };
        if (m.role === 'assistant' && m.reasoning) wire.reasoning_content = m.reasoning;
        return wire;
      });

    let wasAborted = false;
    let headersReceived = false;
    let stagePollTimer = 0;
    const reqId = (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function')
      ? crypto.randomUUID()
      : `chat-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

    const stopStagePoll = () => {
      if (stagePollTimer) {
        clearTimeout(stagePollTimer);
        stagePollTimer = 0;
      }
    };

    const scheduleStagePoll = (delayMs) => {
      stopStagePoll();
      if (headersReceived || !Chat.streaming) return;
      stagePollTimer = setTimeout(async () => {
        stagePollTimer = 0;
        if (headersReceived || !Chat.streaming || assistant.content || assistant.reasoning) return;
        try {
          const snap = await api('chat/stage?id=' + encodeURIComponent(reqId));
          if (!headersReceived && Chat.streaming && !assistant.content && !assistant.reasoning && snap && snap.phase) {
            const prevMeta = assistant.stageMeta || {};
            const snapPhase = snap.phase || '';
            const snapCold = snapPhase === 'waking' || snapPhase === 'loading' || Boolean(snap.cold_load) || Boolean(prevMeta.coldLoad);
            assistant.stage = snapPhase;
            if (Number(snap.prompt_tokens) > 0) assistant.stageTokens = Number(snap.prompt_tokens);
            assistant.stageMeta = {
              subphase: snap.subphase || '',
              provider: snap.provider || prevMeta.provider || '',
              localEngine: Boolean(snap.local_engine || prevMeta.localEngine),
              coldLoad: snapCold,
              doneBytes: Number(snap.done_bytes) || 0,
              totalBytes: Number(snap.total_bytes) || 0,
              readBps: Number(snap.read_bps) || 0,
              doneLayers: Number(snap.done_layers) || 0,
              totalLayers: Number(snap.total_layers) || 0,
              doneTokens: Number(snap.done_tokens) || 0,
              cachedTokens: Number(snap.cached_tokens) || 0,
              externalVolume: Boolean(snap.external_volume),
            };
            patchWaitingDOM(assistant);
          }
        } catch { /* best-effort */ }
        if (!headersReceived && Chat.streaming && !assistant.content && !assistant.reasoning) {
          scheduleStagePoll(380);
        }
      }, delayMs);
    };

    const waitTicker = setInterval(() => {
      if (!Chat.streaming) return;
      if (!assistant.content && !assistant.reasoning) {
        patchWaitingDOM(assistant);
      } else if (assistant.reasoning && !assistant.content) {
        const rLabel = $('chat-stream-reasoning-label');
        if (rLabel) rLabel.textContent = reasoningSummaryLabel(assistant);
      }
    }, 1000);
    try {
      const tmeta = thinkingModeMeta(Chat.thinkingMode);
      const payload = {
        conversation_id: Chat.currentId,
        alias: Chat.selectedAlias,
        messages: history,
        enable_thinking: tmeta.enable,
        reasoning_effort: tmeta.effort,
      };
      if (retry) payload.retry = true;
      if (regenerate) payload.regenerate = true;

      scheduleStagePoll(180);

      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: {
          Authorization: 'Bearer ' + sessionStorage.getItem('mako-session'),
          'Content-Type': 'application/json',
          'X-Mako-Request-Id': reqId,
        },
        body: JSON.stringify(payload),
        signal: Chat.abort.signal,
      });
      headersReceived = true;
      stopStagePoll();
      if (!res.ok) {
        let msg = '请求失败（HTTP ' + res.status + '）';
        try { const d = await res.json(); msg = d.error?.message || msg; } catch {}
        throw new Error(msg);
      }
      if ((res.headers.get('content-type') || '').includes('text/event-stream')) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let nl;
          while ((nl = buffer.indexOf('\n')) >= 0) {
            const line = buffer.slice(0, nl).trim();
            buffer = buffer.slice(nl + 1);
            if (!line.startsWith('data:')) continue;
            const data = line.slice(5).trim();
            if (!data || data === '[DONE]') continue;
            let ev;
            try {
              ev = JSON.parse(data);
            } catch {
              /* partial JSON line: keep buffering */
              continue;
            }
            if (ev.error && ev.error.message) {
              throw new Error(ev.error.message);
            }
            const stageEv = ev.x_mako_stage || ev.x_modeldock_stage;
            if (stageEv && typeof stageEv === 'object') {
              const prevMeta = assistant.stageMeta || {};
              const phase = stageEv.phase || '';
              assistant.stage = phase;
              assistant.stageTokens = Number(stageEv.prompt_tokens) || 0;
              const wasCold = Boolean(prevMeta.coldLoad || phase === 'loading');
              if (phase === 'loading') {
                assistant.stageMeta = {
                  subphase: stageEv.subphase || '',
                  provider: prevMeta.provider || 'Mako Native',
                  localEngine: true,
                  coldLoad: true,
                  doneBytes: Number(stageEv.done_bytes) || 0,
                  totalBytes: Number(stageEv.total_bytes) || 0,
                  readBps: Number(stageEv.read_bps) || 0,
                  doneLayers: Number(stageEv.done_layers) || 0,
                  totalLayers: Number(stageEv.total_layers) || 0,
                  externalVolume: Boolean(stageEv.external_volume),
                };
              } else if (phase === 'prefill') {
                assistant.stageMeta = {
                  subphase: stageEv.subphase || '',
                  provider: prevMeta.provider || 'Mako Native',
                  localEngine: true,
                  coldLoad: wasCold,
                  doneTokens: Number(stageEv.done_tokens) || 0,
                  cachedTokens: Number(stageEv.cached_tokens) || 0,
                };
              } else {
                assistant.stageMeta = {
                  provider: prevMeta.provider || 'Mako Native',
                  localEngine: true,
                  coldLoad: wasCold,
                };
              }
              chatSchedulePaint();
            }
            const nativeEv = ev.x_mako_native || ev.x_modeldock_native;
            if (nativeEv && typeof nativeEv === 'object') {
              assistant.nativeStats = nativeEv;
            }
            const choice = ev.choices && ev.choices[0] ? ev.choices[0] : {};
            if (choice.finish_reason === 'length') assistant.truncated = true;
            const delta = choice.delta || {};
            if (delta.reasoning_content) appendStream('reason', delta.reasoning_content);
            else if (delta.reasoning) appendStream('reason', delta.reasoning);
            if (delta.content) appendStream('body', delta.content);
            if (choice.message && choice.message.content) appendStream('body', choice.message.content);
          }
        }
      } else {
        const data = await res.json();
        const nativeData = data.x_mako_native || data.x_modeldock_native;
        if (nativeData && typeof nativeData === 'object') {
          assistant.nativeStats = nativeData;
        }
        const firstChoice = data.choices && data.choices[0] ? data.choices[0] : {};
        if (firstChoice.finish_reason === 'length') assistant.truncated = true;
        const msg = firstChoice.message ? firstChoice.message : {};
        if (msg.reasoning_content) appendStream('reason', msg.reasoning_content);
        if (msg.content) appendStream('body', msg.content);
      }
    } catch (e) {
      if (e.name === 'AbortError') {
        wasAborted = true;
      } else {
        assistant.error = e.message;
      }
    } finally {
      headersReceived = true;
      stopStagePoll();
      clearInterval(waitTicker);
      if (Chat.reasonStartAt && !Chat.reasonDurationMs) {
        Chat.reasonDurationMs = Date.now() - Chat.reasonStartAt;
        assistant.reasonDurationMs = Chat.reasonDurationMs;
      }
      assistant.streaming = false;
      Chat.streaming = false;
      Chat.abort = null;
      clearTimeout(chatPaintTimer);
      chatPaintTimer = 0;

      // If stopped before receiving anything, drop the empty ghost bubble cleanly
      if (wasAborted && !assistant.content && !assistant.reasoning && !assistant.error) {
        Chat.messages.pop();
        const streamRow = $('chat-stream-row');
        if (streamRow) streamRow.remove();
        toast('已停止生成');
      } else {
        if (wasAborted) assistant.aborted = true;
        // Surgically swap only the final assistant row so input/scroll/earlier messages stay untouched
        const streamRow = $('chat-stream-row');
        const idx = Chat.messages.length - 1;
        if (streamRow) {
          streamRow.outerHTML = bubbleHtml(assistant, idx, true);
        } else {
          updateThreadDOM(false);
        }
      }

      updateChatHeaderDOM();
      updateComposerActionDOM();
      chatScroll(false);
      chatRefreshListOnly();
      if (window.MakoNative?.refresh) window.MakoNative.refresh();
    }
  }

  async function chatSend() {
    if (Chat.streaming) return;
    const text = Chat.draft.trim();
    if (!text && !Chat.images.length) return;
    if (!Chat.selectedAlias) { toast('请先选择模型'); return; }
    if (Chat.images.length) {
      // Base64 is ASCII. Measure only the JSON envelope and text to avoid
      // encoding another copy of every full-resolution image on the UI thread.
      const envelope = Chat.images.map(() => ({ type: 'image_url', image_url: { url: '' } }));
      if (text) envelope.unshift({ type: 'text', text });
      const bytes = new TextEncoder().encode(JSON.stringify(envelope)).length
        + Chat.images.reduce((sum, url) => sum + url.length, 0);
      if (bytes > 32 * 1024 * 1024) {
        toast('单条消息编码后不能超过 32 MiB，请减少图片或缩小尺寸');
        return;
      }
    }

    try {
      if (!Chat.currentId) {
        const conv = await api('chats', 'POST', { alias: Chat.selectedAlias });
        Chat.chats.unshift(conv);
        Chat.currentId = conv.id;
        Chat.messages = [];
        updateChatListDOM();
      }
    } catch (e) {
      toast(e.message);
      return;
    }

    // Clear trailing error bubble if user sends a fresh message after an error
    if (Chat.messages.length && Chat.messages[Chat.messages.length - 1].error) {
      Chat.messages.pop();
    }

    const parts = [];
    if (text) parts.push({ type: 'text', text });
    for (const d of Chat.images) parts.push({ type: 'image_url', image_url: { url: d } });
    Chat.messages.push({
      role: 'user',
      content: parts.length > 1 || Chat.images.length ? parts : text,
    });

    Chat.draft = '';
    Chat.drafts.set(Chat.currentId, '');
    Chat.images = [];
    updateAttachmentsDOM();
    syncDraftToInput();
    const input = $('chat-input');
    if (input) {
      input.focus();
      queueMicrotask(() => {
        if (input.isConnected && input.value === '\n' && Chat.draft === '\n') {
          Chat.draft = '';
          Chat.drafts.set(Chat.currentId || '', '');
          syncDraftToInput();
        }
      });
    }

    await runStream({ retry: false, regenerate: false });
  }

  async function chatRetryLast() {
    if (Chat.streaming || !Chat.currentId || !Chat.selectedAlias) return;
    if (Chat.messages.length && Chat.messages[Chat.messages.length - 1].error) {
      Chat.messages.pop();
    }
    if (!Chat.messages.length || Chat.messages[Chat.messages.length - 1].role !== 'user') return;
    await runStream({ retry: true, regenerate: false });
  }

  async function chatRegenerateLast() {
    if (Chat.streaming || !Chat.currentId || !Chat.selectedAlias) return;
    if (Chat.messages.length < 2) return;
    if (Chat.messages[Chat.messages.length - 1].role !== 'assistant') return;
    Chat.messages.pop();
    if (Chat.messages[Chat.messages.length - 1].role !== 'user') return;
    await runStream({ retry: false, regenerate: true });
  }

  function chatStop() {
    if (Chat.abort) Chat.abort.abort();
  }

  // ---- Copy Button Instant Feedback ----
  async function copyWithFeedback(text, btn) {
    await copy(text);
    if (!btn) return;
    const prev = btn.innerHTML;
    btn.classList.add('copied');
    btn.innerHTML = `${icon('check')}<span>已复制</span>`;
    clearTimeout(btn._copyTimer);
    btn._copyTimer = setTimeout(() => {
      if (btn.isConnected) {
        btn.classList.remove('copied');
        btn.innerHTML = prev;
      }
    }, 1600);
  }

  // ---- Public Module Interface ----
  window.MakoChat = {
    view() {
      if (!state) return '<div class="loading-state">正在连接本机模型服务…</div>';
      queueMicrotask(() => window.MakoChat.mounted());
      const models = ensureSelectedModel();
      if (!Chat.loaded) {
        Chat.loaded = true;
        chatRefresh(true);
      }
      return `<div class="chat-layout ${Chat.sidebarOpen ? '' : 'sidebar-collapsed'}">
        <aside class="chat-side" aria-label="对话列表">
          <div class="chat-side-top">
            <button type="button" class="button primary chat-new" data-chat-action="new-chat">${icon('plus')}新对话</button>
          </div>
          <div class="chat-search-wrap">
            ${icon('search')}
            <input id="chat-search" type="search" placeholder="搜索对话…" value="${h(Chat.search)}" aria-label="搜索对话">
          </div>
          <div class="chat-list" id="chat-list">${chatListHtml()}</div>
          <div class="chat-side-foot"><span>本机 chats.db</span><span id="chat-count">${Chat.chats.length ? `${Chat.chats.length} 个会话` : ''}</span></div>
        </aside>

        <section class="chat-main" id="chat-main">
          <header class="chat-head" id="chat-head">
            <div class="chat-head-left">
              <button type="button" class="icon-button chat-side-toggle" data-chat-action="toggle-sidebar" title="${Chat.sidebarOpen ? '收起对话列表' : '展开对话列表'}" aria-label="切换对话列表" aria-expanded="${Chat.sidebarOpen}">${icon('sidebar')}</button>
              <div class="chat-title-wrap" id="chat-title-wrap">${headerTitleHtml()}</div>
            </div>
            <div class="chat-head-right">
              <div id="chat-native-slot">${window.MakoNative?.chatPillHtml ? window.MakoNative.chatPillHtml(Chat.streaming) : ''}</div>
              <label class="chat-model" title="切换当前对话模型">
                ${icon('layers')}
                <select id="chat-model" aria-label="选择模型" ${Chat.streaming || !models.length ? 'disabled' : ''}>${modelOptionsHtml(models)}</select>
              </label>
            </div>
          </header>

          <div class="chat-stage">
            <div class="chat-scroll" id="chat-scroll">
              <div class="chat-thread" id="chat-thread">${messagesHtml()}</div>
            </div>
            <button type="button" class="chat-scroll-bottom" id="chat-scroll-bottom" data-chat-action="scroll-bottom" hidden aria-label="回到底部">${icon('chevronDown')}<span>回到底部</span></button>
            <div class="chat-drop-overlay" id="chat-drop-overlay" hidden>
              <div class="chat-drop-card">${icon('image')}<strong>松开添加图片</strong><span>最多 4 张 · 仅支持多模态模型</span></div>
            </div>
          </div>

          <div class="chat-composer-wrap">
            <div class="chat-composer" id="chat-composer">
              <div class="chat-attachments" id="chat-attachments" ${Chat.images.length ? '' : 'hidden'}>${attachmentsHtml()}</div>
              <textarea id="chat-input" rows="1" placeholder="${models.length ? '输入消息，或粘贴 / 拖入图片…' : '请先在模型库添加 OpenAI 兼容模型'}" ${models.length ? '' : 'disabled'}></textarea>
              <div class="chat-composer-bar">
                <div class="chat-composer-left">
                  <button type="button" class="button ghost small chat-attach-btn" data-chat-action="attach" title="添加图片（支持粘贴或拖入）" aria-label="添加图片" ${!models.length || Chat.streaming ? 'disabled' : ''}>${icon('image')}<span id="chat-attach-label">${Chat.images.length ? `图片 ${Chat.images.length}/4` : '图片'}</span></button>
                  <button type="button" class="button ghost small chat-attach-btn chat-think-btn ${thinkingModeMeta(Chat.thinkingMode).active ? 'is-active' : ''}" id="chat-think-btn" data-chat-action="toggle-thinking" aria-pressed="${thinkingModeMeta(Chat.thinkingMode).active}" title="${h(thinkingModeMeta(Chat.thinkingMode).title)}" ${!models.length || Chat.streaming ? 'disabled' : ''}>${icon('spark')}<span id="chat-think-label">${h(thinkingModeMeta(Chat.thinkingMode).label)}</span></button>
                  <span class="chat-composer-hint">Enter 发送 · Shift+Enter 换行</span>
                </div>
                <div class="chat-composer-right" id="chat-composer-action">${composerActionHtml()}</div>
              </div>
            </div>
            <input type="file" id="chat-file" accept="image/*" multiple hidden>
          </div>
        </section>
      </div>`;
    },

    mounted() {
      syncDraftToInput();
      const scroll = $('chat-scroll');
      if (scroll && !scroll.dataset.bound) {
        scroll.dataset.bound = '1';
        scroll.addEventListener('scroll', () => {
          Chat.pinnedToBottom = isNearBottom(scroll);
          updateScrollButton();
        }, { passive: true });
      }
      chatScroll(true);
    },

    isMounted() {
      return Boolean(Chat.loaded && document.querySelector('#main .chat-layout'));
    },

    onStateUpdate() {
      if (!this.isMounted()) return;
      updateChatHeaderDOM();
      if (Chat.images.length) updateAttachmentsDOM();
      else updateComposerActionDOM();
      if (!Chat.messages.length && !Chat.loadingMessages) {
        updateThreadDOM(false);
      }
    },

    onRefresh() {
      if (this.isMounted()) chatRefreshListOnly();
    },

    startWithModel(alias) {
      if (Chat.streaming) { toast('请先停止正在生成的回复'); return; }
      Chat.selectedAlias = alias;
      Chat.currentId = null;
      Chat.messages = [];
      Chat.images = [];
      Chat.draft = '';
      if (typeof navigate === 'function') navigate('chat');
      queueMicrotask(() => {
        if (this.isMounted()) {
          updateChatListDOM();
          updateChatHeaderDOM();
          updateThreadDOM(true);
          updateAttachmentsDOM();
          syncDraftToInput();
          const input = $('chat-input');
          if (input) input.focus();
        }
      });
    },

    renderMarkdown,
  };

  // ---- Delegated Event Listeners ----
  document.addEventListener('click', e => {
    const el = e.target.closest('[data-chat-action]');
    if (!el) return;
    const action = el.dataset.chatAction;
    const id = el.dataset.id;

    if (action === 'new-chat') chatStartNew();
    else if (action === 'open-chat') { if (id && id !== Chat.currentId) chatOpen(id); }
    else if (action === 'del-chat') { e.stopPropagation(); chatDelete(id); }
    else if (action === 'cancel-del') { e.stopPropagation(); clearTimeout(Chat.pendingTimer); Chat.pendingDelete = null; updateChatListDOM(); }
    else if (action === 'toggle-sidebar') {
      Chat.sidebarOpen = !Chat.sidebarOpen;
      saveSidebarPref(Chat.sidebarOpen);
      const layout = document.querySelector('.chat-layout');
      if (layout) layout.classList.toggle('sidebar-collapsed', !Chat.sidebarOpen);
      el.setAttribute('aria-expanded', String(Chat.sidebarOpen));
      el.title = Chat.sidebarOpen ? '收起对话列表' : '展开对话列表';
    }
    else if (action === 'start-rename') startRename();
    else if (action === 'cancel-rename') cancelRename();
    else if (action === 'send') chatSend();
    else if (action === 'stop') chatStop();
    else if (action === 'retry-msg') chatRetryLast();
    else if (action === 'regen-msg') chatRegenerateLast();
    else if (action === 'scroll-bottom') {
      Chat.pinnedToBottom = true;
      const sc = $('chat-scroll');
      if (sc) sc.scrollTo({ top: sc.scrollHeight, behavior: 'smooth' });
      updateScrollButton();
    }
    else if (action === 'attach') { const f = $('chat-file'); if (f) f.click(); }
    else if (action === 'toggle-thinking') {
      Chat.thinkingMode = Chat.thinkingMode === 'low' ? 'high' : (Chat.thinkingMode === 'high' ? 'off' : 'low');
      saveThinkingMode(Chat.thinkingMode);
      updateComposerActionDOM();
    }
    else if (action === 'remove-image') {
      Chat.images.splice(Number(el.dataset.index), 1);
      updateAttachmentsDOM();
    }
    else if (action === 'preview-image') {
      if (el.dataset.src) openLightbox(el.dataset.src);
    }
    else if (action === 'copy-code') {
      const code = el.closest('.chat-code')?.querySelector('code');
      if (code) copyWithFeedback(code.textContent, el);
    }
    else if (action === 'copy-msg') {
      const m = Chat.messages[Number(el.dataset.index)];
      if (m) copyWithFeedback(plainMessageText(m.content) || m.reasoning || '', el);
    }
    else if (action === 'fill-prompt') {
      const input = $('chat-input');
      if (input && !input.disabled) {
        Chat.draft = el.dataset.prompt || '';
        Chat.drafts.set(Chat.currentId || '', Chat.draft);
        syncDraftToInput();
        input.focus();
        input.setSelectionRange(input.value.length, input.value.length);
      }
    }
    else if (action === 'goto-models') { if (typeof navigate === 'function') navigate('models'); }
    else if (action === 'goto-accounts') { if (typeof navigate === 'function') navigate('accounts'); }
    else if (action === 'goto-add-account') { if (typeof openEditor === 'function') openEditor('account'); }
  });

  document.addEventListener('dblclick', e => {
    if (e.target.closest('[data-chat-dblclick="rename"]')) startRename();
  });

  document.addEventListener('submit', e => {
    if (e.target.id === 'chat-rename-form') {
      e.preventDefault();
      const inp = $('chat-rename-input');
      if (inp) commitRename(inp.value);
    }
  });

  document.addEventListener('toggle', e => {
    if (e.target.id === 'chat-stream-reasoning-wrap' && Chat.streaming) {
      // Mark manual user override unless triggered synchronously by auto-collapse
      Chat.reasoningToggledByUser = true;
    }
  }, true);

  let chatAutosizeRaf = 0;
  document.addEventListener('input', e => {
    if (e.target.id === 'chat-input') {
      Chat.draft = e.target.value;
      Chat.drafts.set(Chat.currentId || '', Chat.draft);
      updateComposerActionDOM();
      if (!chatAutosizeRaf) {
        chatAutosizeRaf = requestAnimationFrame(() => {
          chatAutosizeRaf = 0;
          const inp = $('chat-input');
          if (inp) chatAutosize(inp);
        });
      }
    } else if (e.target.id === 'chat-search') {
      Chat.search = e.target.value;
      updateChatListDOM();
    }
  });

  document.addEventListener('change', e => {
    if (e.target.id === 'chat-model') handleModelChange(e.target.value);
    if (e.target.id === 'chat-file') { chatAddImages(e.target.files); e.target.value = ''; }
  });

  document.addEventListener('keydown', e => {
    if (e.target.id === 'chat-rename-input' && e.key === 'Escape') {
      e.preventDefault();
      cancelRename();
      return;
    }
    // keyCode 229 covers WebKit IME composition Enter where isComposing can lag
    if (e.target.id === 'chat-input' && e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      chatSend();
      return;
    }
    if (window.MakoChat.isMounted()) {
      if (e.key === 'Escape' && Chat.streaming && !document.querySelector('dialog[open]')) {
        e.preventDefault();
        chatStop();
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'n' && !document.querySelector('dialog[open]')) {
        e.preventDefault();
        chatStartNew();
      }
    }
  });

  document.addEventListener('paste', async e => {
    if (!window.MakoChat.isMounted() || e.defaultPrevented || e.isTrusted === false) return;
    const target = e.target;
    if (target.id !== 'chat-input' && (target.isContentEditable || target.id === 'chat-rename-input' ||
        target.id === 'chat-search' ||
        target.closest?.('input,textarea,select,[contenteditable="true"]'))) return;
    const clipboard = e.clipboardData;
    const files = [...(clipboard?.items || [])]
      .filter(item => item.type?.startsWith('image/'))
      .map(item => item.getAsFile()).filter(Boolean);
    if (!files.length) files.push(...[...(clipboard?.files || [])].filter(f => f.type?.startsWith('image/')));
    const hasClipboardImages = files.length > 0;
    if (hasClipboardImages) e.preventDefault();
    const bridge = window.webkit?.messageHandlers?.native;
    if (bridge) {
      const draft = Chat.images;
      let result;
      try {
        result = await bridge.postMessage({ action: 'read-pasteboard-images', only_file_urls: hasClipboardImages });
      } catch { /* Older hosts still support WebKit's image files. */ }
      if (draft !== Chat.images || !window.MakoChat.isMounted()) return;
      if (result?.images?.length) {
        addImageDataURLs(result.images);
        return;
      }
    }
    if (hasClipboardImages) await chatAddImages(files);
  });

  // Drag-and-drop images with crisp visual drop overlay
  document.addEventListener('dragenter', e => {
    if (!e.target.closest?.('.chat-main')) return;
    if (![...(e.dataTransfer?.types || [])].includes('Files')) return;
    e.preventDefault();
    Chat.dragDepth++;
    const overlay = $('chat-drop-overlay');
    if (overlay) overlay.hidden = false;
  }, false);

  document.addEventListener('dragover', e => {
    if (!e.target.closest?.('.chat-main')) return;
    e.preventDefault();
  }, false);

  document.addEventListener('dragleave', e => {
    if (!e.target.closest?.('.chat-main')) return;
    Chat.dragDepth = Math.max(0, Chat.dragDepth - 1);
    if (Chat.dragDepth === 0) {
      const overlay = $('chat-drop-overlay');
      if (overlay) overlay.hidden = true;
    }
  }, false);

  document.addEventListener('drop', e => {
    if (!e.target.closest?.('.chat-main')) return;
    e.preventDefault();
    Chat.dragDepth = 0;
    const overlay = $('chat-drop-overlay');
    if (overlay) overlay.hidden = true;
    chatAddImages(e.dataTransfer?.files || []);
  }, false);
})();

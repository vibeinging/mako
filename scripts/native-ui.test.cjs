const { test } = require('node:test');
const assert = require('node:assert/strict');
const providers = require('../pkg/makocore/providers.json');
const nativeUI = require('../ui/app/native.js');
const { formatNativeStats, formatWaitingStage, describeWaitingStage } = require('../ui/app/chat.js');

test('providers.json includes native-metal at the top of 本机服务', () => {
  const localPresets = providers.filter(p => p.group === '本机服务');
  assert.ok(localPresets.length >= 3);
  const first = localPresets[0];
  assert.equal(first.id, 'native-metal');
  assert.equal(first.name, 'Mako Native');
  assert.equal(first.url, 'http://127.0.0.1:17322/v1');
  assert.equal(first.protocol, 'openai');
  assert.equal(first.alias, 'native');
  assert.ok(first.docs.startsWith('https://'));
  assert.match(first.checked_at, /^\d{4}-\d{2}-\d{2}$/);
});

test('native.js formatting helpers handle bytes, speeds, latencies, percentages, sources, pressure and HTML escaping', () => {
  assert.equal(nativeUI.formatBytesGiB(36077725280), '33.6 GiB');
  assert.equal(nativeUI.formatBytesGiB(512 * 1024 * 1024), '0.5 GiB');
  assert.equal(nativeUI.formatBytesGiB(64 * 1024 * 1024), '64 MiB');
  assert.equal(nativeUI.formatBytesGiB(0), '—');
  assert.equal(nativeUI.formatBytesGiB(-5), '—');

  assert.equal(nativeUI.formatSpeed(56.84), '56.8 tok/s');
  assert.equal(nativeUI.formatSpeed(0), '—');

  assert.equal(nativeUI.formatMs(45.2), '45 ms');
  assert.equal(nativeUI.formatMs(1250), '1.25 s');
  assert.equal(nativeUI.formatMs(null), '—');

  assert.equal(nativeUI.formatPercent(0.834), '83%');
  assert.equal(nativeUI.formatPercent(83.4), '83%');
  assert.equal(nativeUI.formatPercent(0), '—');

  assert.equal(nativeUI.sourceLabel('ollama'), 'Ollama 零拷贝');
  assert.equal(nativeUI.sourceLabel('lmstudio'), 'LM Studio');
  assert.equal(nativeUI.sourceLabel('gguf'), '本机 GGUF');
  assert.deepEqual(nativeUI.archBadge('bert', true), {
    label: '向量 · bert',
    tone: 'info',
    kind: 'embedding',
    hint: '支持 /v1/embeddings',
  });
  assert.deepEqual(nativeUI.archBadge('qwen3moe', true), {
    label: 'qwen3moe',
    tone: '',
    kind: 'chat',
    hint: '',
  });
  assert.deepEqual(nativeUI.archBadge('unknown', false), {
    label: '不支持生成 · unknown',
    tone: 'paused',
    kind: 'unsupported',
    hint: '仅索引（非对话模型）',
  });

  assert.deepEqual(nativeUI.memoryPressureBadge('normal'), { label: '内存正常', tone: 'success' });
  assert.deepEqual(nativeUI.memoryPressureBadge('warning'), { label: '内存偏高', tone: 'warning' });
  assert.deepEqual(nativeUI.memoryPressureBadge('critical'), { label: '内存紧张', tone: 'error' });

  assert.equal(
    nativeUI.escapeHtml('<img src=x onerror="alert(1)">&\''),
    '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&amp;&#39;'
  );
});

test('chat.js formatNativeStats builds concise neutral telemetry pill text', () => {
  assert.equal(
    formatNativeStats({
      decode_tps: 56.82,
      ttft_ms: 45.4,
      mtp_accept_rate: 0.83,
      cached_prefix_tokens: 120,
    }),
    '56.8 tok/s · 首字 45 ms · MTP 83% · 前缀复用 120'
  );
  assert.equal(
    formatNativeStats({
      decode_tps: 42,
      ttft_ms: 1500,
      mtp_accept_rate: 75,
      cached_prefix_tokens: 0,
    }),
    '42.0 tok/s · 首字 1.50 s · MTP 75%'
  );
  assert.equal(formatNativeStats(null), '');
  assert.equal(formatNativeStats({}), '');
});

test('chat.js formatWaitingStage formats loading, prefill, queued and default waiting labels with elapsed time', () => {
  assert.equal(formatWaitingStage('loading', 0, 0), '正在从磁盘载入模型权重至统一内存…');
  assert.equal(formatWaitingStage('loading', 0, 12500), '正在从磁盘载入模型权重至统一内存 · 12s…');
  assert.equal(formatWaitingStage('prefill', 103, 65000), '正在预填充上下文 (103 tokens) · 1m 05s…');
  assert.equal(formatWaitingStage('queued', 0, 3000), '正在等待上一条本地推理完成 · 3s…');
  assert.equal(formatWaitingStage('', 0, 5000), '正在等待模型响应 · 5s…');
  assert.equal(formatWaitingStage('waking', 0, 2000), '正在唤醒本机 Metal 推理引擎 · 2s…');
  assert.equal(
    formatWaitingStage('loading', 0, 4000, { subphase: 'metal_bind', doneLayers: 24, totalLayers: 41 }),
    '正在绑定 GPU 层权重与重排量化矩阵 (24/41 层) · 4s…'
  );
  assert.equal(
    formatWaitingStage('loading', 0, 15000, { subphase: 'ollama_load', totalBytes: 36077725280 }),
    '首次加载 · Ollama 正在从磁盘载入模型权重 (33.6 GiB) · 15s…'
  );
  assert.equal(
    formatWaitingStage('prefill', 2699, 3000, { doneTokens: 1024 }),
    '正在预填充上下文 (1024 / 2699 tokens) · 3s…'
  );
});

test('chat.js describeWaitingStage builds staged progress view-models for Native, Ollama, and cloud routes', () => {
  // Fast cloud call stays lightweight inline mode
  const fastCloud = describeWaitingStage('connecting', 0, 500, { subphase: 'remote_connect', provider: '百炼' });
  assert.equal(fastCloud.mode, 'inline');
  assert.equal(fastCloud.pillLabel, '生成中');
  assert.equal(fastCloud.steps, null);

  // Fast warm local turn (Native or Ollama already in memory) NEVER shows the loading card
  const warmFast = describeWaitingStage('prefill', 128, 400, {
    subphase: 'ollama_prefill',
    provider: 'Ollama',
    localEngine: true,
    coldLoad: false,
  });
  assert.equal(warmFast.mode, 'inline');
  assert.equal(warmFast.pillLabel, '生成中');
  assert.equal(warmFast.steps, null);

  // Native external-SSD prewarm determinate byte progress + slow USB warning (cold load -> immediate 3-step card)
  const slowUsb = describeWaitingStage('loading', 0, 5000, {
    subphase: 'prewarm',
    localEngine: true,
    coldLoad: true,
    externalVolume: true,
    doneBytes: 12.4 * (1024 ** 3),
    totalBytes: 33.6 * (1024 ** 3),
    readBps: 40 * (1024 ** 2),
  });
  assert.equal(slowUsb.mode, 'card');
  assert.equal(slowUsb.pillLabel, '加载模型');
  assert.equal(slowUsb.progress.mode, 'determinate');
  assert.equal(slowUsb.progress.percent, 37);
  assert.equal(slowUsb.hintTone, 'warning');
  assert.equal(slowUsb.steps[0].state, 'done');
  assert.equal(slowUsb.steps[1].state, 'active');
  assert.equal(slowUsb.steps[2].state, 'pending');

  // Native metal_bind determinate layer progress
  const bind = describeWaitingStage('loading', 0, 28000, {
    subphase: 'metal_bind',
    localEngine: true,
    coldLoad: true,
    doneLayers: 20,
    totalLayers: 40,
  });
  assert.equal(bind.progress.mode, 'determinate');
  assert.equal(bind.progress.percent, 50);
  assert.match(bind.detail, /20 \/ 40 层/);

  // Local Ollama cold load -> immediate 3-step card even at 100ms
  const ollamaCold = describeWaitingStage('loading', 0, 100, {
    subphase: 'ollama_load',
    provider: 'Ollama',
    localEngine: true,
    coldLoad: true,
    totalBytes: 36077725280,
  });
  assert.equal(ollamaCold.mode, 'card');
  assert.equal(ollamaCold.progress.mode, 'indeterminate');
  assert.match(ollamaCold.detail, /33\.6 GiB/);
  assert.equal(ollamaCold.steps[1].label, '加载模型');

  // Post-cold prefill keeps 3-step cold pipeline so card doesn't collapse mid-cold-start
  const postColdPrefill = describeWaitingStage('prefill', 1024, 300, {
    localEngine: true,
    coldLoad: true,
    doneTokens: 512,
  });
  assert.equal(postColdPrefill.mode, 'card');
  assert.equal(postColdPrefill.pillLabel, '预填充');
  assert.equal(postColdPrefill.steps[1].state, 'done');
  assert.equal(postColdPrefill.steps[2].state, 'active');

  // Long warm prefill (>= 1.8s) shows prefill-only progress card with NO loading steps
  const warmLongPrefill = describeWaitingStage('prefill', 2699, 2200, {
    localEngine: true,
    coldLoad: false,
    doneTokens: 1024,
    cachedTokens: 512,
  });
  assert.equal(warmLongPrefill.mode, 'card');
  assert.equal(warmLongPrefill.pillLabel, '预填充');
  assert.equal(warmLongPrefill.progress.mode, 'determinate');
  assert.equal(warmLongPrefill.progress.percent, 38);
  assert.equal(warmLongPrefill.steps, null);
  assert.match(warmLongPrefill.detail, /1,024 \/ 2,699 tokens/);
  assert.match(warmLongPrefill.detail, /已复用前缀 512/);
});

test('native.js specBadge and formatSpecFoot render DFlash2, MTP fallback, and none cleanly', () => {
  assert.deepEqual(
    nativeUI.specBadge({
      dflash_enabled: true,
      spec_mode: 'dflash2+ngram',
      mean_accept_len: 3.45,
    }),
    {
      mode: 'dflash2+ngram',
      label: 'DFlash2 + 4-Gram (无损)',
      tone: 'success',
      detail: '平均连中 3.45 tok/轮',
    }
  );
  assert.equal(
    nativeUI.formatSpecFoot({
      dflash_enabled: true,
      spec_mode: 'dflash2+ngram',
      mean_accept_len: 3.45,
      draft_accept_rate: 62.4,
    }),
    '平均连中 3.45 tok/轮 · 接受率 62%'
  );

  assert.deepEqual(
    nativeUI.specBadge({
      dflash_enabled: true,
      spec_mode: 'dflash2',
      mean_accept_len: 1.0,
    }),
    {
      mode: 'dflash2',
      label: 'DFlash2 块扩散 M=8',
      tone: 'success',
      detail: '',
    }
  );
  assert.equal(
    nativeUI.formatSpecFoot({
      dflash_enabled: true,
      spec_mode: 'dflash2',
      mean_accept_len: 1.0,
    }),
    'DFlash2 块扩散 M=8 已就绪'
  );

  assert.deepEqual(
    nativeUI.specBadge({
      dflash_enabled: false,
      mtp_enabled: true,
      spec_mode: 'mtp',
      last_stats: { mtp_accept_rate: 83 },
    }),
    {
      mode: 'mtp',
      label: 'MTP M=2',
      tone: '',
      detail: '接受率 83%',
    }
  );
  assert.equal(
    nativeUI.formatSpecFoot({
      dflash_enabled: false,
      mtp_enabled: true,
      spec_mode: 'mtp',
      last_stats: { mtp_accept_rate: 83 },
    }),
    'MTP 接受率 83%'
  );

  assert.deepEqual(
    nativeUI.specBadge({
      dflash_enabled: false,
      mtp_enabled: true,
      spec_mode: 'none',
    }),
    {
      mode: 'none',
      label: '',
      tone: 'paused',
      detail: '',
    }
  );
  assert.equal(
    nativeUI.formatSpecFoot({
      dflash_enabled: false,
      mtp_enabled: false,
      spec_mode: 'none',
    }),
    '首条原生推理后更新'
  );
  assert.deepEqual(nativeUI.specBadge(null), {
    mode: 'none',
    label: '',
    tone: 'paused',
    detail: '',
  });
});

test('chat.js formatNativeStats renders compact DFlash2 telemetry and stays unobtrusive when absent', () => {
  assert.equal(
    formatNativeStats({
      decode_tps: 94.6,
      ttft_ms: 42.1,
      dflash_enabled: true,
      spec_mode: 'dflash2+ngram',
      mean_accept_len: 3.84,
      cached_prefix_tokens: 120,
    }),
    '94.6 tok/s · 首字 42 ms · DFlash2 3.8× · 前缀复用 120'
  );
  assert.equal(
    formatNativeStats({
      decode_tps: 88.2,
      ttft_ms: 51,
      spec_mode: 'dflash2',
      mean_accept_len: 2.5,
    }),
    '88.2 tok/s · 首字 51 ms · DFlash2 2.5×'
  );
  assert.equal(
    formatNativeStats({
      decode_tps: 48.0,
      ttft_ms: 60,
      dflash_enabled: true,
      spec_mode: 'dflash2+ngram',
      mean_accept_len: 1.0,
    }),
    '48.0 tok/s · 首字 60 ms'
  );
  assert.equal(nativeUI.residencySummary(null), null);
  assert.equal(nativeUI.residencySummary({ running: false, status: { loaded_model: 'qwen4:35b' } }), null);
  assert.equal(nativeUI.residencySummary({ running: true, status: { loaded_model: '' } }), null);
  assert.deepEqual(
    nativeUI.residencySummary({
      running: true,
      status: {
        loaded_model: 'qwen4:35b-a3b-uncensored',
        gpu_bytes: 24485457408,
        busy: false,
        warming: false,
        memory_pressure: 'normal',
      },
    }),
    {
      model: 'qwen4:35b-a3b-uncensored',
      gpuLabel: '22.8 GiB',
      softMoe: { active: false, policy: '', hotNativeExperts: 0, totalExperts: 0, badge: '' },
      expertCache: { dynamic: false, hitRateLabel: '—', memoryMode: 'auto', memoryBudgetBytes: 0 },
      slim: {
        ready: false, observedTokens: 0, currentGpuLabel: '—', estGpuLabel: '—',
        estExtPleLabel: '—', estStandaloneLabel: '—', coverageLabel: '—',
      },
      busy: false,
      warming: false,
      pressure: { label: '内存正常', tone: 'success' },
    }
  );
  assert.equal(
    nativeUI.residencySummary({
      running: true,
      status: { loaded_model: 'qwen4:35b-a3b-q4_K_M', gpu_bytes: 21260088115, busy: true },
    }).busy,
    true
  );
  assert.equal(
    formatNativeStats({
      decode_tps: 48.0,
      ttft_ms: 60,
      dflash_enabled: false,
      spec_mode: 'none',
      mean_accept_len: 0,
    }),
    '48.0 tok/s · 首字 60 ms'
  );
});

test('native residency shows actual hit rate and both file size estimates', () => {
  const GiB = 1024 ** 3;
  const info = nativeUI.residencySummary({
    running: true,
    status: {
      loaded_model: 'local',
      memory_mode: 'budget',
      memory_budget_bytes: 12 * GiB,
      expert_cache: { active: true, expert_hit_rate: 0.978, layer_hit_rate: 0.7 },
      slim: {
        ready: true, observed_tokens: 17001, retained_coverage: 0.932,
        current_gpu_bytes: 21 * GiB, est_slim_gpu_bytes: 11 * GiB,
        est_ext_ple_file_bytes: Math.round(11.4 * GiB), est_standalone_file_bytes: 24 * GiB,
      },
    },
  });
  assert.deepEqual(info.expertCache, {
    dynamic: true, hitRateLabel: '98%', memoryMode: 'budget', memoryBudgetBytes: 12 * GiB,
  });
  assert.deepEqual(info.slim, {
    ready: true, observedTokens: 17001, currentGpuLabel: '21.0 GiB', estGpuLabel: '11.0 GiB',
    estExtPleLabel: '11.4 GiB', estStandaloneLabel: '24.0 GiB', coverageLabel: '93%',
  });
});

test('native memory settings use binary GiB and clear the cap for auto and full', () => {
  for (const value of ['8', '10', '12', '16', 'auto', 'full']) {
    const budget = Number(value) || 0;
    assert.deepEqual(nativeUI.memorySettings(value), {
      memory_mode: budget ? 'budget' : value,
      memory_budget_bytes: budget * 1024 ** 3,
      reload_if_loaded: true,
    });
  }
  assert.equal(nativeUI.formatFraction(0), '0%');
  assert.equal(nativeUI.formatFraction(1), '100%');
  for (const value of [null, undefined, NaN, -1, 98, Infinity]) {
    assert.equal(nativeUI.formatFraction(value), '—');
  }
  const early = nativeUI.slimSummary({ observed_tokens: 12, retained_coverage: 0.99 });
  assert.equal(early.ready, false);
  assert.equal(early.observedTokens, 12);

  const rawSlim = {
    current_gpu_bytes: 21 * 1024 ** 3,
    est_slim_gpu_bytes: 11 * 1024 ** 3,
    est_ext_ple_file_bytes: Math.round(11.4 * 1024 ** 3),
    est_standalone_file_bytes: Math.round(24.5 * 1024 ** 3),
    target_keep_ratio: 0.5,
  };
  assert.deepEqual(nativeUI.estimateSlimPreset(rawSlim, 0.5, true), {
    gpuLabel: '11.0 GiB',
    fileLabel: '11.4 GiB',
  });
  assert.deepEqual(nativeUI.estimateSlimPreset(rawSlim, 0.625, true), {
    gpuLabel: '13.5 GiB',
    fileLabel: '13.9 GiB',
  });
  assert.deepEqual(nativeUI.estimateSlimPreset(rawSlim, 0.625, false), {
    gpuLabel: '13.5 GiB',
    fileLabel: '27.0 GiB',
  });
});

test('KV settings leave memory policy untouched and badges reflect live telemetry only', () => {
  for (const [mode, quant] of [['auto', 'fp16'], ['full', 'fp16'], ['flash_kv', 'fp16'], ['flash_kv', 'q8_0']]) {
    assert.deepEqual(nativeUI.kvSettings(mode, quant), { kv_mode: mode, kv_quant: quant, reload_if_loaded: true });
  }
  assert.equal(nativeUI.kvBadge(), '');
  assert.equal(nativeUI.kvBadge({ kv_mode: 'flash_kv', flash_kv: { active: false, encrypted: true } }), '');
  const kv = { active: true, gpu_kv_bytes: 89 * 1024 ** 2, nvme_kv_bytes: 0, encrypted: false };
  assert.equal(nativeUI.kvBadge({ flash_kv: kv }), 'Flash-KV · GPU 89 MiB / NVMe 0 B');
  kv.encrypted = true;
  kv.nvme_kv_bytes = 2 * 1024 ** 3;
  assert.equal(nativeUI.kvBadge({ flash_kv: kv }), 'Flash-KV · GPU 89 MiB / NVMe 2.0 GiB · AES-256-GCM');
});

test('native controls scope suggestions to the profiled model and keep early access on the card', () => {
  const vm = require('node:vm');
  const fs = require('node:fs');
  const context = { window: {}, document: { addEventListener() {} } };
  vm.runInNewContext(fs.readFileSync(require.resolve('../ui/app/native.js'), 'utf8'), context);
  const controls = context.window.MakoNative;
  const model = 'local"<test>';
  const status = {
    loaded_model: model,
    memory_mode: 'budget', memory_budget_bytes: 12 * 1024 ** 3,
    expert_cache: { active: true, expert_hit_rate: 0.98 },
    slim: { ready: false, observed_tokens: 1 },
  };
  controls.accept({ running: true, status });
  const sidebar = controls.sidebarCardHtml();
  assert.match(sidebar, /命中 98%/);
  assert.match(sidebar, /value="12" selected/);
  assert.doesNotMatch(sidebar, /<test>|生成精简版|Trap|Slot|REAP|LFU/i);
  assert.equal(controls.slimButtonHtml(model), '');
  assert.match(controls.memoryControlsHtml(true), /生成精简版/);
  assert.doesNotMatch(controls.memoryControlsHtml(true), /已学习日常习惯/);
  status.kv_mode = 'flash_kv';
  status.kv_quant = 'q8_0';
  status.flash_kv = { active: true, encrypted: true, gpu_kv_bytes: 1024 ** 2, nvme_kv_bytes: 0 };
  status.busy = true;
  controls.accept({ running: true, status });
  const busyCard = controls.sidebarCardHtml();
  assert.match(busyCard, /data-native-kv[^>]*disabled/);
  assert.match(busyCard, /value="flash_kv:q8_0" selected/);
  assert.match(busyCard, /Flash-KV · GPU 1 MiB \/ NVMe 0 B · AES-256-GCM/);
  status.busy = false;
  status.slim.ready = true;
  controls.accept({ running: true, status });
  assert.match(controls.slimButtonHtml(model), /已学习日常习惯 · 生成精简版/);
  assert.match(controls.slimButtonHtml(model), /local&quot;&lt;test&gt;/);
  assert.equal(controls.slimButtonHtml('other'), '');
  controls.accept({ running: true, status: {}, imported_models: [{ model }] });
  assert.equal(controls.sidebarCardHtml(), '');
  assert.match(controls.memoryControlsHtml(true), /生成精简版/);
});

test('external-drive sequential pre-warm UI formats progress, throughput, slow-USB hint, and residency badge', () => {
  const GiB = 1024 ** 3;
  const MiB = 1024 ** 2;
  assert.equal(nativeUI.formatThroughput(805 * MiB), '805 MiB/s');
  assert.equal(nativeUI.formatThroughput(2.5 * GiB), '2.50 GiB/s');
  assert.equal(nativeUI.formatThroughput(0), '');

  const loading = nativeUI.loadingSummary({
    running: true,
    status: {
      loaded_model: '',
      loading_model: 'qwen4:35b-a3b-q4_K_M',
      external_volume: true,
      warm_done_bytes: Math.round(8.4 * GiB),
      warm_total_bytes: Math.round(20.6 * GiB),
      warm_bps: 805 * MiB,
    },
  });
  assert.equal(loading.model, 'qwen4:35b-a3b-q4_K_M');
  assert.equal(loading.externalVolume, true);
  assert.equal(loading.doneLabel, '8.4 GiB');
  assert.equal(loading.totalLabel, '20.6 GiB');
  assert.equal(loading.speedLabel, '805 MiB/s');
  assert.equal(loading.slowUsb, false);
  assert.ok(loading.progress > 0.40 && loading.progress < 0.42);
  assert.equal(nativeUI.loadingSummary({ running: true, status: { loaded_model: 'x', loading_model: '' } }), null);

  assert.equal(
    formatWaitingStage('loading', 0, 10000, {
      doneBytes: Math.round(8.4 * GiB),
      totalBytes: Math.round(20.6 * GiB),
      readBps: 805 * MiB,
      externalVolume: true,
    }),
    '正在从外置盘顺序预热模型权重 8.4 / 20.6 GiB (41% · 805 MiB/s) · 10s…'
  );
  assert.match(
    formatWaitingStage('loading', 0, 5000, {
      doneBytes: Math.round(0.3 * GiB),
      totalBytes: Math.round(20.6 * GiB),
      readBps: 45 * MiB,
      externalVolume: true,
    }),
    /检测到慢速 USB 接口/
  );
  assert.equal(
    formatWaitingStage('loading', 0, 2000, {
      doneBytes: Math.round(12.0 * GiB),
      totalBytes: Math.round(20.6 * GiB),
      readBps: 4 * GiB,
      externalVolume: false,
    }),
    '正在载入模型权重至统一内存 12.0 / 20.6 GiB (58% · 4.00 GiB/s) · 2s…'
  );

  const vm = require('node:vm');
  const fs = require('node:fs');
  const context = { window: {}, document: { addEventListener() {} }, setTimeout: () => 1, clearTimeout() {} };
  vm.runInNewContext(fs.readFileSync(require.resolve('../ui/app/native.js'), 'utf8'), context);
  const controls = context.window.MakoNative;
  controls.accept({
    running: true,
    status: {
      loaded_model: '',
      loading_model: 'qwen4:35b-a3b-q4_K_M',
      external_volume: true,
      warm_done_bytes: Math.round(8.4 * GiB),
      warm_total_bytes: Math.round(20.6 * GiB),
      warm_bps: 805 * MiB,
    },
  });
  const loadingCard = controls.sidebarCardHtml();
  assert.match(loadingCard, /外置盘预热中 41%/);
  assert.match(loadingCard, /8\.4 GiB \/ 20\.6 GiB · 805 MiB\/s/);
  assert.match(loadingCard, /<progress class="native-warm-progress"/);
  assert.match(controls.chatPillHtml(true), /外置盘预热 41% · 805 MiB\/s/);

  controls.accept({
    running: true,
    status: {
      loaded_model: 'qwen4:35b-a3b-q4_K_M',
      loading_model: '',
      external_volume: true,
      gpu_bytes: Math.round(20.6 * GiB),
    },
  });
  assert.match(controls.sidebarCardHtml(), /qwen4:35b-a3b-q4_K_M · 外置卷/);
});

test('KV selector posts a partial policy once while a model reload is pending', async () => {
  const vm = require('node:vm');
  const fs = require('node:fs');
  const calls = [];
  let change, finish;
  const context = {
    window: {},
    document: { addEventListener(type, fn) { if (type === 'change') change = fn; } },
    api(path, method, body) {
      calls.push([path, method, { ...body }]);
      return new Promise(resolve => { finish = resolve; });
    },
    toast() {},
  };
  vm.runInNewContext(fs.readFileSync(require.resolve('../ui/app/native.js'), 'utf8'), context);
  const controls = context.window.MakoNative;
  const status = { loaded_model: 'test', memory_mode: 'budget', memory_budget_bytes: 8 * 1024 ** 3 };
  controls.accept({ running: true, status });
  const event = { target: {
    closest: selector => selector.includes('[data-native-kv]') ? event.target : null,
    hasAttribute: key => key === 'data-native-kv',
    value: 'flash_kv:q8_0',
  } };
  const pending = change(event);
  await change(event);
  assert.deepEqual(calls, [['native/autopilot', 'POST', {
    kv_mode: 'flash_kv', kv_quant: 'q8_0', reload_if_loaded: true,
  }]]);
  assert.match(controls.sidebarCardHtml(), /data-native-kv[^>]*disabled/);
  finish({ ...status, kv_mode: 'flash_kv', kv_quant: 'q8_0' });
  await pending;
  assert.match(controls.sidebarCardHtml(), /value="flash_kv:q8_0" selected/);
  assert.doesNotMatch(controls.sidebarCardHtml(), /data-native-kv[^>]*disabled/);
});

function nativeTestControls(api) {
  const listeners = {};
  const context = {
    window: {}, document: { addEventListener(name, fn) { listeners[name] = fn; } },
    setTimeout: () => 1, clearTimeout() {}, toast() {}, api,
  };
  require('node:vm').runInNewContext(require('node:fs').readFileSync(require.resolve('../ui/app/native.js'), 'utf8'), context);
  return { controls: context.window.MakoNative, change: listeners.change };
}

test('Soft-MoE presets and custom budgets round-trip through the memory selector and autopilot', async () => {
  const requests = [];
  const { controls, change } = nativeTestControls(async (path, method, body) => {
    requests.push([path, method, { ...body }]);
    return body;
  });
  for (const gib of [16, 12, 13.5, 0]) {
    const value = gib ? `soft_moe:${gib}` : 'soft_moe';
    const expected = { memory_mode: 'soft_moe', memory_budget_bytes: gib * 1024 ** 3, reload_if_loaded: true };
    assert.deepEqual(nativeUI.memorySettings(value), expected);
    controls.accept({ running: true, status: expected });
    const html = controls.memoryControlsHtml();
    assert.ok(html.includes(`value="${value}" selected`));
    assert.match(html, /软分层 16 GiB（零读盘）/);
    assert.match(html, /软分层 12 GiB（极限 2-bit）/);
    const el = { value, hasAttribute: () => false };
    await change({ target: { closest: () => el } });
    assert.deepEqual(requests.pop(), ['native/autopilot', 'POST', expected]);
  }
});

test('Soft-MoE and Flash-KV badges coexist only when active', () => {
  const GiB = 1024 ** 3;
  const status = {
    loaded_model: 'local', soft_moe_policy: 'hybrid',
    soft_moe: { active: true, hot_native_bytes: 5 * GiB, cold_q2_bytes: 7 * GiB, hot_native_experts: 8, total_experts: 40 },
    flash_kv: { active: true, gpu_kv_bytes: GiB, nvme_kv_bytes: 0 },
  };
  const badge = 'Soft-MoE · 热原生 5.0 GiB / 冷 Q2 7.0 GiB · 0 读盘';
  assert.equal(nativeUI.softMoeBadge(), '');
  assert.equal(nativeUI.softMoeBadge(status), badge);
  const data = { running: true, status };
  assert.deepEqual(nativeUI.residencySummary(data).softMoe, {
    active: true, policy: 'hybrid', hotNativeExperts: 8, totalExperts: 40, badge,
  });
  const { controls } = nativeTestControls();
  controls.accept(data);
  assert.ok(controls.sidebarCardHtml().includes(badge));
  assert.match(controls.memoryControlsHtml(true), /Flash-KV/);
  status.soft_moe.hot_native_bytes = 0;
  assert.match(nativeUI.softMoeBadge(status), /热原生 0 B/);
  status.soft_moe.active = false;
  assert.equal(nativeUI.softMoeBadge(status), '');
  assert.doesNotMatch(controls.memoryControlsHtml(), /Soft-MoE/);
});

test('Soft-MoE loading uses layer progress even after byte warmup and while reloading', () => {
  const { controls } = nativeTestControls();
  for (const [subphase, title, short] of [
    ['soft_moe_transcode', '首次构建 2-bit 冷专家缓存', '构建 2-bit 冷专家缓存'],
    ['soft_moe_bind', '正在装载软分层双池权重', '装载软分层双池权重'],
  ]) {
    for (const [done, total, bounded] of [[0, 0, 0], [-1, 40, 0], [10, 40, 10], [42, 40, 40]]) {
      const data = { running: true, status: {
        loading_model: 'local', loaded_model: 'old', load_subphase: subphase,
        load_done_layers: done, load_total_layers: total,
        warm_total_bytes: 100, warm_done_bytes: 100, external_volume: true, warm_bps: 10,
      } };
      controls.accept(data);
      const info = nativeUI.loadingSummary(data);
      assert.equal(info.subphase, subphase);
      assert.equal(info.doneLayers, bounded);
      assert.equal(info.totalLayers, total);
      assert.equal(info.slowUsb, false);
      const ratio = total ? bounded / total : 0;
      assert.equal(info.progress, ratio);
      const html = controls.sidebarCardHtml();
      assert.ok(html.includes(short));
      assert.ok(controls.chatPillHtml().includes(short));
      assert.doesNotMatch(html, /预热|MiB\/s/);
      if (total) {
        assert.ok(html.includes(`${bounded} / ${total} 层`));
        assert.ok(html.includes(`value="${ratio.toFixed(3)}"`));
      } else {
        assert.doesNotMatch(html, /<progress[^>]*value=|NaN|0 \/ 0/);
      }
      const meta = { subphase, doneLayers: done, totalLayers: total, doneBytes: 100, totalBytes: 100 };
      const layers = total ? ` (${bounded}/${total} 层)` : '';
      assert.equal(formatWaitingStage('loading', 0, 2000, meta), `${title}${layers} · 2s…`);
      const card = describeWaitingStage('loading', 0, 2000, meta);
      assert.equal(card.title, title);
      assert.equal(card.detail, total ? `${bounded}/${total} 层` : '');
      assert.deepEqual(card.progress, { mode: total ? 'determinate' : 'indeterminate', percent: ratio * 100 });
    }
  }
});

test('vision badges distinguish model support, readiness and loaded state', async () => {
  assert.equal(nativeUI.visionBadge({ vision: true }), '视觉');
  assert.equal(nativeUI.visionBadge({ vision: false }), '');
  const { controls } = nativeTestControls(async () => ({
    account_id: 'local', models: [{ id: 'vl', vision: true }, { id: 'text' }],
  }));
  const data = {
    running: true, account_id: 'local', imported_models: [{ model: 'vl' }, { model: 'text' }],
    status: { loaded_model: 'vl', vision_capable: true },
  };
  controls.accept(data);
  await Promise.resolve();
  controls.accept({ ...data, models: [] });
  assert.match(controls.chatPillHtml(), /视觉就绪/);
  assert.match(controls.slimButtonHtml('vl'), />视觉</);
  assert.equal(controls.slimButtonHtml('text'), '');
  assert.equal(controls.routeVision({ account_id: 'local', model: 'text' }), false);
  assert.equal(controls.routeVision({ account_id: 'other', model: 'text' }), undefined);
  assert.equal(controls.routeVision({ account_id: 'local', model: 'unknown' }), undefined);
  controls.accept({ ...data, status: { ...data.status, vision_loaded: true } });
  assert.match(controls.sidebarCardHtml(), /视觉已加载/);
  assert.equal(formatWaitingStage('vision_encode', 0, 500), '正在解析图片…');
  const card = describeWaitingStage('vision_encode', 0, 5000, { coldLoad: true });
  assert.equal(card.title, '正在解析图片…');
  assert.match(card.detail, /Metal 视觉编码器/);
  assert.match(card.hint, /缓存/);
  assert.equal(card.steps[2].label, '解析图片');
});

function chatImageFixture(postMessage) {
  const listeners = {};
  const attachments = {};
  const notices = [];
  const input = { focus() { this.focused = true; } };
  const window = { MakoEmbed: {}, MakoNative: { routeVision: route => route?.vision } };
  if (postMessage) window.webkit = { messageHandlers: { native: { postMessage } } };
  const context = {
    window, document: { addEventListener(name, fn) { listeners[name] = fn; }, querySelector() { return null; } },
    $: id => ({ 'chat-attachments': attachments, 'chat-input': input })[id],
    routes: () => [{ alias: '', vision: false }, { alias: 'local', vision: true }],
    activeRoutes: () => [{ alias: 'local' }], account: () => ({ protocol: 'openai' }),
    toast: text => notices.push(text), h: value => value, icon: () => '',
    TextEncoder, queueMicrotask() {},
    URL: { createObjectURL: () => 'blob:local', revokeObjectURL() {} },
    Image: class { width = 10; height = 10; set src(value) { this.onload(); } },
    FileReader: class { readAsDataURL(file) { this.result = file.data; this.onload(); } },
  };
  require('node:vm').runInNewContext(require('node:fs').readFileSync(require.resolve('../ui/app/chat.js'), 'utf8'), context);
  window.MakoChat.isMounted = () => true;
  return { window, input, attachments, notices, paste: listeners.paste, keydown: listeners.keydown };
}

test('MakoEmbed.addImages filters unsafe and oversized URLs, focuses input and caps at four', () => {
  const { window, input, attachments } = chatImageFixture();
  const url = 'data:image/png;base64,AAAA';
  window.MakoEmbed.addImages(['file:///image', url + '"', url + 'A'.repeat(28 * 1024 * 1024)]);
  assert.equal(attachments.innerHTML, undefined);
  window.MakoEmbed.addImages([url, url, url, url, url]);
  assert.equal(attachments.hidden, false);
  assert.equal(input.focused, true);
  assert.equal(attachments.innerHTML.match(/<img /g).length, 4);
  assert.match(attachments.innerHTML, /仅支持文本/);
});

test('global paste prefers Finder originals, falls back to screenshot once and respects other inputs', async () => {
  const calls = [];
  const original = 'data:image/png;base64,AQID';
  const thumbnail = 'data:image/png;base64,AAAA';
  const { window, paste, attachments } = chatImageFixture(async message => {
    calls.push(message);
    return { images: calls.length === 2 ? [] : [original] };
  });
  const event = {
    target: {}, preventDefault() { this.prevented = true; },
    clipboardData: { items: [{ type: 'image/png', getAsFile: () => ({ type: 'image/png', size: 3, data: thumbnail }) }] },
  };
  await paste(event);
  assert.ok(event.prevented);
  assert.equal(calls[0].action, 'read-pasteboard-images');
  assert.equal(calls[0].only_file_urls, true);
  assert.ok(attachments.innerHTML.includes(original));
  assert.ok(!attachments.innerHTML.includes(thumbnail));
  await paste(event);
  assert.equal(attachments.innerHTML.match(/<img /g).length, 2);
  assert.ok(attachments.innerHTML.includes(thumbnail));
  await paste({ target: {}, clipboardData: { items: [] } });
  assert.equal(calls[2].only_file_urls, false);
  assert.equal(attachments.innerHTML.match(/<img /g).length, 3);
  await paste({ ...event, target: { id: 'chat-search', closest: () => true } });
  await paste({ ...event, target: { isContentEditable: true } });
  await paste({ ...event, target: { id: 'chat-rename-input' } });
  window.MakoChat.isMounted = () => false;
  await paste(event);
  assert.equal(calls.length, 3);
});

test('combined image content over 32 MiB keeps the draft and warns before sending', () => {
  const { window, attachments, notices, keydown } = chatImageFixture();
  window.MakoChat.startWithModel('local');
  const url = 'data:image/png;base64,' + 'A'.repeat(16 * 1024 * 1024);
  window.MakoEmbed.addImages([url, url]);
  const before = attachments.innerHTML;
  keydown({ target: { id: 'chat-input' }, key: 'Enter', preventDefault() {} });
  assert.match(notices.at(-1), /32 MiB/);
  assert.equal(attachments.innerHTML, before);
});

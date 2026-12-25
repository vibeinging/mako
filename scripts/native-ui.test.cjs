const { test } = require('node:test');
const assert = require('node:assert/strict');
const providers = require('../pkg/makocore/providers.json');
const nativeUI = require('../ui/app/native.js');
const { formatNativeStats, formatWaitingStage } = require('../ui/app/chat.js');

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

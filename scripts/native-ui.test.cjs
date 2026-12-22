const { test } = require('node:test');
const assert = require('node:assert/strict');
const providers = require('../ui/providers.json');
const nativeUI = require('../ui/native.js');
const { formatNativeStats, formatWaitingStage } = require('../ui/chat.js');

test('providers.json includes native-metal at the top of 本机服务', () => {
  const localPresets = providers.filter(p => p.group === '本机服务');
  assert.ok(localPresets.length >= 3);
  const first = localPresets[0];
  assert.equal(first.id, 'native-metal');
  assert.equal(first.name, 'ModelDock Native');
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

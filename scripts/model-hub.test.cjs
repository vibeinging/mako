const { test } = require('node:test');
const assert = require('node:assert/strict');
const hub = require('../ui/app/model-hub.js');

test('buildMirrorURL builds HuggingFace official and hf-mirror URLs and rejects unsafe inputs', () => {
  assert.equal(
    hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q4_K_M.gguf', 'hf'),
    'https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf'
  );
  assert.equal(
    hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q4_K_M.gguf', 'hf-mirror'),
    'https://hf-mirror.com/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf'
  );
  // Default mirror is official HuggingFace
  assert.equal(
    hub.buildMirrorURL('bartowski/Llama-3.2-3B-Instruct-GGUF', 'Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
    'https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf'
  );

  // Security rejections
  assert.equal(hub.buildMirrorURL('../evil/repo', 'model.gguf', 'hf'), '');
  assert.equal(hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', '../escape.gguf', 'hf'), '');
  assert.equal(hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', 'sub/model.gguf', 'hf'), '');
  assert.equal(hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', '.hidden.gguf', 'hf'), '');
  assert.equal(hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', 'model.bin', 'hf'), '');
  assert.equal(hub.buildMirrorURL('no-slash', 'model.gguf', 'hf'), '');
  assert.equal(hub.buildMirrorURL('', 'model.gguf', 'hf'), '');
});

test('formatVolumeOption formats internal, external, and fallback volume labels', () => {
  assert.equal(
    hub.formatVolumeOption({
      path: '/Users/demo/Library/Application Support/Mako/models',
      label: '内置磁盘',
      external: false,
      free_bytes: 120 * 1024 ** 3,
      total_bytes: 500 * 1024 ** 3,
    }),
    '内置磁盘 · 剩余 120 GiB'
  );
  assert.equal(
    hub.formatVolumeOption({
      path: '/Volumes/SamsungSSD/MakoModels',
      label: '外置盘 · SamsungSSD',
      external: true,
      free_bytes: 42.5 * 1024 ** 3,
      total_bytes: 1000 * 1024 ** 3,
    }),
    '外置盘 · SamsungSSD · 剩余 42.5 GiB'
  );
  assert.equal(
    hub.formatVolumeOption({
      path: '/custom/models',
      label: '自定义目录 · models',
      free_bytes: 0,
    }),
    '自定义目录 · models'
  );
  assert.equal(hub.formatVolumeOption(null), '');
});

test('formatHubBytes formats B, KiB, MiB, GiB, TiB and invalid values', () => {
  assert.equal(hub.formatHubBytes(0), '0 B');
  assert.equal(hub.formatHubBytes(512), '512 B');
  assert.equal(hub.formatHubBytes(256 * 1024), '256 KiB');
  assert.equal(hub.formatHubBytes(12.5 * 1024 ** 2), '12.5 MiB');
  assert.equal(hub.formatHubBytes(250 * 1024 ** 2), '250 MiB');
  assert.equal(hub.formatHubBytes(5 * 1024 ** 3), '5.0 GiB');
  assert.equal(hub.formatHubBytes(18.6 * 1024 ** 3), '18.6 GiB');
  assert.equal(hub.formatHubBytes(256 * 1024 ** 3), '256 GiB');
  assert.equal(hub.formatHubBytes(1.5 * 1024 ** 4), '1.50 TiB');
  assert.equal(hub.formatHubBytes(-1), '—');
  assert.equal(hub.formatHubBytes(NaN), '—');
});

test('formatHubSpeed formats B/s, KiB/s, MiB/s, GiB/s and invalid values', () => {
  assert.equal(hub.formatHubSpeed(0), '—');
  assert.equal(hub.formatHubSpeed(-100), '—');
  assert.equal(hub.formatHubSpeed(NaN), '—');
  assert.equal(hub.formatHubSpeed(500), '500 B/s');
  assert.equal(hub.formatHubSpeed(640 * 1024), '640 KiB/s');
  assert.equal(hub.formatHubSpeed(48.3 * 1024 ** 2), '48.3 MiB/s');
  assert.equal(hub.formatHubSpeed(1.25 * 1024 ** 3), '1.25 GiB/s');
});

test('escapeHtml neutralizes HTML and attribute XSS payloads', () => {
  assert.equal(
    hub.escapeHtml('<script>alert("xss")</script>'),
    '&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;'
  );
  assert.equal(
    hub.escapeHtml(`<img src=x onerror='alert(1)'>&`),
    '&lt;img src=x onerror=&#39;alert(1)&#39;&gt;&amp;'
  );
  assert.equal(hub.escapeHtml(null), '');
  assert.equal(hub.escapeHtml(undefined), '');
});

const { test } = require('node:test');
const assert = require('node:assert/strict');
const hub = require('../ui/app/model-hub.js');

test('buildMirrorURL builds HuggingFace, hf-mirror, and ModelScope URLs and rejects unsafe inputs', () => {
  assert.equal(
    hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q4_K_M.gguf', 'hf'),
    'https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf'
  );
  assert.equal(
    hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q4_K_M.gguf', 'hf-mirror'),
    'https://hf-mirror.com/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf'
  );
  assert.equal(
    hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q4_K_M.gguf', 'modelscope'),
    'https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf'
  );
  // Default mirror is official HuggingFace
  assert.equal(
    hub.buildMirrorURL('bartowski/Llama-3.2-3B-Instruct-GGUF', 'Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
    'https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf'
  );

  // Security rejections
  assert.equal(hub.buildMirrorURL('../evil/repo', 'model.gguf', 'hf'), '');
  assert.equal(hub.buildMirrorURL('../evil/repo', 'model.gguf', 'modelscope'), '');
  assert.equal(hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', '../escape.gguf', 'hf'), '');
  assert.equal(hub.buildMirrorURL('Qwen/Qwen3-8B-GGUF', '../escape.gguf', 'modelscope'), '');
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

test('normalizeSearchMirror maps hf to huggingface and preserves allowed mirrors', () => {
  assert.equal(hub.normalizeSearchMirror('modelscope'), 'modelscope');
  assert.equal(hub.normalizeSearchMirror('hf-mirror'), 'hf-mirror');
  assert.equal(hub.normalizeSearchMirror('huggingface'), 'huggingface');
  assert.equal(hub.normalizeSearchMirror('hf'), 'huggingface');
  assert.equal(hub.normalizeSearchMirror('unknown-mirror'), 'modelscope');
});

test('ramFitMeta maps comfortable, tight, offload, and unknown RAM-fit labels', () => {
  assert.deepEqual(hub.ramFitMeta('comfortable', '内存充裕'), { label: '内存充裕', tone: 'success' });
  assert.deepEqual(hub.ramFitMeta('tight', '内存偏紧'), { label: '内存偏紧', tone: 'warning' });
  assert.deepEqual(hub.ramFitMeta('offload', '需按需换页 / 外置盘'), { label: '需按需换页 / 外置盘', tone: 'error' });
  assert.deepEqual(hub.ramFitMeta('unknown', ''), { label: '未知大小', tone: 'paused' });
});

test('renderSearchResultsMarkup renders repo list, mirror badges, counts, and escapes HTML', () => {
  const html = hub.renderSearchResultsMarkup([
    {
      repo: 'Qwen/Qwen3-8B-GGUF',
      owner: 'Qwen',
      name: 'Qwen3-8B-GGUF',
      downloads: 12540,
      likes: 88,
      summary: 'Qwen3 8B <script>alert(1)</script>',
      mirror: 'modelscope',
      page_url: 'https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF',
    },
  ], 'Qwen/Qwen3-8B-GGUF');

  assert.match(html, /Qwen\/Qwen3-8B-GGUF/);
  assert.match(html, /魔搭/);
  assert.match(html, /下载 12\.5k/);
  assert.match(html, /收藏 88/);
  assert.match(html, /已展开/);
  assert.doesNotMatch(html, /<script>/);
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);

  const emptyHtml = hub.renderSearchResultsMarkup([]);
  assert.match(emptyHtml, /未找到匹配的 GGUF 仓库/);
});

test('renderRepoFilesMarkup renders quant, size, RAM-fit badge, split shard, and SHA-256 indicator', () => {
  const sha = 'a'.repeat(64);
  const html = hub.renderRepoFilesMarkup({
    repo: 'Qwen/Qwen3-8B-GGUF',
    mirror: 'modelscope',
    ram_bytes: 24 * 1024 ** 3,
    files: [
      {
        filename: 'Qwen3-8B-Q4_K_M.gguf',
        path: 'Qwen3-8B-Q4_K_M.gguf',
        size_bytes: 5 * 1024 ** 3,
        quant: 'Q4_K_M',
        sha256: sha,
        url: 'https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf',
        is_split: false,
        shard_index: 0,
        shard_total: 0,
        ram_fit: 'comfortable',
        ram_fit_label: '内存充裕',
      },
      {
        filename: 'Qwen3-32B-Q8_0-00001-of-00003.gguf',
        path: 'Q8_0/Qwen3-32B-Q8_0-00001-of-00003.gguf',
        size_bytes: 22 * 1024 ** 3,
        quant: 'Q8_0',
        sha256: '',
        url: 'https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Q8_0/Qwen3-32B-Q8_0-00001-of-00003.gguf',
        is_split: true,
        shard_index: 1,
        shard_total: 3,
        ram_fit: 'offload',
        ram_fit_label: '需按需换页 / 外置盘',
      },
    ],
  }, [{ filename: 'Qwen3-8B-Q4_K_M.gguf', state: 'running' }]);

  assert.match(html, /Qwen3-8B-Q4_K_M\.gguf/);
  assert.match(html, /Q4_K_M/);
  assert.match(html, /5\.0 GiB/);
  assert.match(html, /内存充裕/);
  assert.match(html, /SHA-256/);
  assert.match(html, /下载中…/);
  assert.match(html, /分片 1\/3/);
  assert.match(html, /需按需换页 \/ 外置盘/);
  assert.match(html, /本机内存 24\.0 GiB/);
});

test('buildFileDownloadPayload includes sha256, url, hf_repo, filename, mirror, and target_dir', () => {
  const sha = 'b'.repeat(64);
  const payload = hub.buildFileDownloadPayload(
    'Qwen/Qwen3-8B-GGUF',
    {
      filename: 'Qwen3-8B-Q4_K_M.gguf',
      quant: 'Q4_K_M',
      sha256: sha.toUpperCase(),
      url: 'https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf',
    },
    'modelscope',
    '/Volumes/SSD/MakoModels'
  );
  assert.deepEqual(payload, {
    url: 'https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf',
    hf_repo: 'Qwen/Qwen3-8B-GGUF',
    filename: 'Qwen3-8B-Q4_K_M.gguf',
    mirror: 'modelscope',
    target_dir: '/Volumes/SSD/MakoModels',
    sha256: sha,
    display_name: 'Qwen3-8B-GGUF (Q4_K_M)',
  });
});

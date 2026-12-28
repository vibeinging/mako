'use strict';
// Native Metal Engine lightweight residency & local model sync integration.
// Follows neutral desktop-tool styling and reuses app.js globals (h, icon, api, toast, load).
(() => {
  function escapeHtml(v) {
    return typeof h === 'function'
      ? h(v)
      : String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function formatBytesGiB(bytes) {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n <= 0) return '—';
    const gib = n / (1024 ** 3);
    if (gib >= 0.1) return `${gib.toFixed(gib >= 100 ? 0 : 1)} GiB`;
    const mib = n / (1024 ** 2);
    if (mib >= 1) return `${mib.toFixed(0)} MiB`;
    return `${Math.round(n / 1024)} KiB`;
  }

  function formatSpeed(tps) {
    const n = Number(tps);
    if (!Number.isFinite(n) || n <= 0) return '—';
    return `${n.toFixed(1)} tok/s`;
  }

  function formatThroughput(bps) {
    const n = Number(bps);
    if (!Number.isFinite(n) || n <= 0) return '';
    const mib = n / (1024 ** 2);
    if (mib >= 1024) return `${(mib / 1024).toFixed(2)} GiB/s`;
    if (mib >= 10) return `${Math.round(mib)} MiB/s`;
    return `${mib.toFixed(1)} MiB/s`;
  }

  function formatMs(ms) {
    const n = Number(ms);
    if (!Number.isFinite(n) || n <= 0) return '—';
    if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
    return `${Math.round(n)} ms`;
  }

  function formatPercent(rate) {
    const n = Number(rate);
    if (!Number.isFinite(n) || n <= 0) return '—';
    const pct = n <= 1 ? n * 100 : n;
    return `${Math.round(pct)}%`;
  }

  function sourceLabel(source) {
    const key = String(source || '').toLowerCase().trim();
    if (key === 'ollama') return 'Ollama 零拷贝';
    if (key === 'lmstudio' || key === 'lm-studio') return 'LM Studio';
    if (key === 'gguf' || key === 'local') return '本机 GGUF';
    return source ? String(source) : '本机存储';
  }

  function archBadge(arch, supported = true) {
    const key = String(arch || '').toLowerCase().trim();
    if (key === 'bert') {
      return { label: '向量 · bert', tone: 'info', kind: 'embedding', hint: '支持 /v1/embeddings' };
    }
    if (!supported) {
      return { label: key ? `不支持生成 · ${key}` : '不支持', tone: 'paused', kind: 'unsupported', hint: '仅索引（非对话模型）' };
    }
    return { label: key || 'gguf', tone: '', kind: 'chat', hint: '' };
  }

  function memoryPressureBadge(pressure) {
    const key = String(pressure || '').toLowerCase().trim();
    if (key === 'normal') return { label: '内存正常', tone: 'success' };
    if (key === 'warn' || key === 'warning' || key === 'high') return { label: '内存偏高', tone: 'warning' };
    if (key === 'critical') return { label: '内存紧张', tone: 'error' };
    return { label: '待机', tone: 'paused' };
  }

  function specBadge(status) {
    if (!status || typeof status !== 'object') {
      return { mode: 'none', label: '', tone: 'paused', detail: '' };
    }
    const mode = String(status.spec_mode || '').toLowerCase().trim();
    const stats = status.last_stats && typeof status.last_stats === 'object' ? status.last_stats : {};
    const meanRaw = Number(status.mean_accept_len || stats.mean_accept_len || 0);
    const meanLen = Number.isFinite(meanRaw) && meanRaw > 1 ? meanRaw : 0;
    const rateRaw = Number(status.draft_accept_rate || stats.draft_accept_rate || stats.mtp_accept_rate || 0);
    const acceptRate = Number.isFinite(rateRaw) && rateRaw > 0 ? rateRaw : 0;

    if (mode === 'dflash2+ngram' || mode === 'dflash2' || (mode !== 'none' && Boolean(status.dflash_enabled))) {
      const label = mode === 'dflash2+ngram' ? 'DFlash2 + 4-Gram (无损)' : 'DFlash2 块扩散 M=8';
      const detail = meanLen > 1 ? `平均连中 ${meanLen.toFixed(2)} tok/轮` : '';
      return {
        mode: mode === 'dflash2+ngram' ? 'dflash2+ngram' : 'dflash2',
        label,
        tone: 'success',
        detail,
      };
    }

    if (mode === 'mtp' || (mode !== 'none' && Boolean(status.mtp_enabled))) {
      return {
        mode: 'mtp',
        label: 'MTP M=2',
        tone: '',
        detail: acceptRate > 0 ? `接受率 ${formatPercent(acceptRate)}` : '',
      };
    }

    return { mode: 'none', label: '', tone: 'paused', detail: '' };
  }

  function formatSpecFoot(status) {
    const spec = specBadge(status);
    const stats = status && typeof status.last_stats === 'object' && status.last_stats ? status.last_stats : {};
    if (spec.mode === 'dflash2+ngram' || spec.mode === 'dflash2') {
      const rate = Number(status?.draft_accept_rate || stats.draft_accept_rate || 0);
      if (spec.detail) {
        return Number.isFinite(rate) && rate > 0
          ? `${spec.detail} · 接受率 ${formatPercent(rate)}`
          : spec.detail;
      }
      return `${spec.label} 已就绪`;
    }
    if (spec.mode === 'mtp') {
      const rate = Number(stats.mtp_accept_rate || status?.draft_accept_rate || 0);
      return Number.isFinite(rate) && rate > 0
        ? `MTP 接受率 ${formatPercent(rate)}`
        : 'MTP 推测解码已就绪';
    }
    return '首条原生推理后更新';
  }

  const GiB = 1024 ** 3;

  function formatFraction(value) {
    return Number.isFinite(value) && value >= 0 && value <= 1 ? `${Math.round(value * 100)}%` : '—';
  }

  function visionBadge(item) {
    if (item?.vision_loaded) return '视觉已加载';
    if (item?.vision_capable) return '视觉就绪';
    return item?.vision ? '视觉' : '';
  }

  function kvBadge(status) {
    const kv = status?.flash_kv;
    if (kv?.active !== true) return '';
    const size = bytes => bytes === 0 ? '0 B' : formatBytesGiB(bytes);
    const encryption = kv.encrypted === true ? ' · AES-256-GCM' : '';
    return `Flash-KV · GPU ${size(kv.gpu_kv_bytes)} / NVMe ${size(kv.nvme_kv_bytes)}${encryption}`;
  }

  function softMoeBadge(status) {
    const soft = status?.soft_moe;
    if (soft?.active !== true) return '';
    const size = bytes => bytes === 0 ? '0 B' : formatBytesGiB(bytes);
    return `Soft-MoE · 热原生 ${size(soft.hot_native_bytes)} / 冷 Q2 ${size(soft.cold_q2_bytes)} · 0 读盘`;
  }

  function kvSettings(mode, quant = 'fp16') {
    return {
      kv_mode: mode === 'full' || mode === 'flash_kv' ? mode : 'auto',
      kv_quant: quant === 'q8_0' ? 'q8_0' : 'fp16',
      reload_if_loaded: true,
    };
  }

  function memorySettings(value) {
    const soft = value === 'soft_moe' || /^soft_moe:\d+(?:\.\d+)?$/.test(value);
    const parsed = Number(soft ? value.slice('soft_moe:'.length) : value);
    const budget = Number.isFinite(parsed) && parsed > 0 ? Math.round(parsed * GiB) : 0;
    return {
      memory_mode: soft ? 'soft_moe' : budget ? 'budget' : value === 'full' ? 'full' : 'auto',
      memory_budget_bytes: budget,
      reload_if_loaded: true,
    };
  }

  function slimSummary(slim = {}) {
    return {
      ready: slim.ready === true,
      observedTokens: Number.isSafeInteger(slim.observed_tokens) && slim.observed_tokens > 0 ? slim.observed_tokens : 0,
      currentGpuLabel: formatBytesGiB(slim.current_gpu_bytes),
      estGpuLabel: formatBytesGiB(slim.est_slim_gpu_bytes),
      estExtPleLabel: formatBytesGiB(slim.est_ext_ple_file_bytes),
      estStandaloneLabel: formatBytesGiB(slim.est_standalone_file_bytes),
      coverageLabel: formatFraction(slim.retained_coverage),
    };
  }

  function estimateSlimPreset(rawSlim = {}, keepRatio = 0.625, externalPle = true) {
    const r = Number.isFinite(Number(keepRatio)) && Number(keepRatio) > 0 && Number(keepRatio) < 1
      ? Number(keepRatio)
      : 0.625;
    const curGpu = Number(rawSlim.current_gpu_bytes) || 0;
    const baseGpu = Number(rawSlim.est_slim_gpu_bytes) || 0;
    const baseRatioRaw = Number(rawSlim.target_keep_ratio);
    const baseRatio = Number.isFinite(baseRatioRaw) && baseRatioRaw > 0 && baseRatioRaw < 1 ? baseRatioRaw : 0.5;
    const baseFile = Number(externalPle ? rawSlim.est_ext_ple_file_bytes : rawSlim.est_standalone_file_bytes) || 0;
    if (curGpu > baseGpu && baseGpu > 0) {
      const routedBytes = (curGpu - baseGpu) / (1 - baseRatio);
      const delta = (r - baseRatio) * routedBytes;
      const estGpu = Math.max(1, Math.round(baseGpu + delta));
      const estFile = baseFile > 0 ? Math.max(1, Math.round(baseFile + delta)) : 0;
      return {
        gpuLabel: formatBytesGiB(estGpu),
        fileLabel: formatBytesGiB(estFile),
      };
    }
    return {
      gpuLabel: formatBytesGiB(baseGpu),
      fileLabel: formatBytesGiB(baseFile),
    };
  }

  function residencySummary(statusData) {
    if (!statusData || typeof statusData !== 'object' || !statusData.running) return null;
    const st = statusData.status;
    if (!st || typeof st !== 'object') return null;
    const model = String(st.loaded_model || '').trim();
    if (!model) return null;
    return {
      model,
      gpuLabel: formatBytesGiB(st.gpu_bytes),
      expertCache: {
        dynamic: st.expert_cache?.active === true,
        hitRateLabel: formatFraction(st.expert_cache?.expert_hit_rate),
        memoryMode: st.memory_mode || 'auto',
        memoryBudgetBytes: Number(st.memory_budget_bytes) || 0,
      },
      softMoe: {
        active: st.soft_moe?.active === true,
        policy: st.soft_moe?.policy || st.soft_moe_policy || '',
        hotNativeExperts: st.soft_moe?.hot_native_experts ?? 0,
        totalExperts: st.soft_moe?.total_experts ?? 0,
        badge: softMoeBadge(st),
      },
      slim: slimSummary(st.slim || {}),
      busy: Boolean(st.busy),
      warming: Boolean(st.warming),
      pressure: memoryPressureBadge(st.memory_pressure),
    };
  }

  function loadingSummary(statusData) {
    if (!statusData || typeof statusData !== 'object' || !statusData.running) return null;
    const st = statusData.status;
    if (!st || typeof st !== 'object') return null;
    const model = String(st.loading_model || '').trim();
    if (!model) return null;
    const totalBytes = Math.max(0, Number(st.warm_total_bytes) || 0);
    const doneBytes = totalBytes > 0 ? Math.min(totalBytes, Math.max(0, Number(st.warm_done_bytes) || 0)) : 0;
    const bps = Math.max(0, Number(st.warm_bps) || 0);
    const externalVolume = Boolean(st.external_volume);
    const subphase = st.load_subphase || '';
    const totalLayers = Math.max(0, Number(st.load_total_layers) || 0);
    const doneLayers = Math.min(totalLayers, Math.max(0, Number(st.load_done_layers) || 0));
    const layerTitle = subphase === 'soft_moe_transcode' ? '构建 2-bit 冷专家缓存'
      : subphase === 'soft_moe_bind' ? '装载软分层双池权重' : '';
    const total = layerTitle ? totalLayers : totalBytes;
    const done = layerTitle ? doneLayers : doneBytes;
    return {
      model,
      externalVolume,
      subphase, doneLayers, totalLayers, layerTitle,
      determinate: total > 0,
      doneBytes,
      totalBytes,
      doneLabel: formatBytesGiB(doneBytes),
      totalLabel: formatBytesGiB(totalBytes),
      progress: total > 0 ? done / total : 0,
      speedLabel: layerTitle ? '' : formatThroughput(bps),
      slowUsb: !layerTitle && externalVolume && bps > 0 && bps < 150 * 1024 * 1024,
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      escapeHtml,
      formatBytesGiB,
      formatSpeed,
      formatThroughput,
      formatMs,
      formatPercent,
      sourceLabel,
      archBadge,
      memoryPressureBadge,
      specBadge,
      formatSpecFoot,
      residencySummary,
      loadingSummary,
      slimSummary,
      estimateSlimPreset,
      formatFraction,
      memorySettings,
      visionBadge,
      kvBadge,
      softMoeBadge,
      kvSettings,
    };
    return;
  }

  let data = null;
  let busyAction = '';
  let loadPollTimer = 0;
  const profiles = new Map();
  const rawProfiles = new Map();

  function syncLoadingPoll() {
    const active = Boolean(loadingSummary(data));
    if (active && !loadPollTimer) {
      loadPollTimer = setTimeout(() => {
        loadPollTimer = 0;
        fetchStatusLite().catch(() => null);
      }, 1000);
    } else if (!active && loadPollTimer) {
      clearTimeout(loadPollTimer);
      loadPollTimer = 0;
    }
  }

  // Lite polls omit the model list. Fetch it once per native account and
  // imported model set, without replacing newer residency data on completion.
  let catalogKey = '';
  let catalog = [];
  function syncCatalog(next) {
    const key = next?.running && next.account_id
      ? JSON.stringify([next.account_id, next.imported_models?.map(r => r.model)]) : '';
    if (next?.models?.length) {
      catalogKey = key;
      catalog = next.models;
      return;
    }
    if (key === catalogKey) return;
    catalogKey = key;
    catalog = [];
    if (!key || !next.imported_models?.length) return;
    api('native/status').then(result => {
      if (catalogKey !== key || result.account_id !== next.account_id) return;
      catalog = result.models || [];
      rerenderActiveViews();
      window.MakoChat?.onStateUpdate?.();
    }).catch(() => { if (catalogKey === key) catalogKey = ''; });
  }

  function routeVision(route) {
    if (!route || !data?.account_id || route.account_id !== data.account_id) return undefined;
    const st = data.status;
    if (st?.loaded_model === route.model && st.vision_capable === true) return true;
    const model = catalog.find(item => item.id === route.model);
    // NativeModelInfo omits the zero-value boolean on known catalog entries.
    return model ? model.vision === true : undefined;
  }

  function acceptStatus(next) {
    syncCatalog(next);
    data = next;
    const info = residencySummary(data);
    if (info) {
      if (info.slim.ready || info.slim.observedTokens) {
        profiles.set(info.model, info.slim);
        rawProfiles.set(info.model, next?.status?.slim || {});
      } else {
        profiles.delete(info.model);
        rawProfiles.delete(info.model);
      }
    }
    syncSlots();
    syncLoadingPoll();
  }

  async function fetchStatusLite() {
    const res = await api('native/status?models=0');
    acceptStatus(res);
    return res;
  }

  // The native model row has a single extension slot shared with the slim action.
  function modelExtrasHtml(model) {
    const badge = routeVision({ account_id: data?.account_id, model }) ? '<span class="tag">视觉</span>' : '';
    return badge + slimButtonHtml(model);
  }

  function slimButtonHtml(model, manual = false) {
    const slim = profiles.get(model);
    if (!slim || (!manual && !slim.ready)) return '';
    return `<button type="button" class="button small native-slim" data-native-action="slim"
      data-model="${escapeHtml(model)}" title="${escapeHtml(model)}" ${busyAction ? 'disabled' : ''}>
      ${slim.ready ? '已学习日常习惯 · 生成精简版' : '生成精简版'}</button>`;
  }

  function memoryControlsHtml(accountCard = false) {
    const st = data?.status;
    const info = residencySummary(data);
    const mode = st?.memory_mode || 'auto';
    const gib = (st?.memory_budget_bytes || 0) / GiB;
    const selected = mode === 'budget' ? String(gib)
      : mode === 'soft_moe' && gib > 0 ? `soft_moe:${gib}` : mode;
    const options = [
      ['auto', '自动（推荐）'], ['8', '极限省内存 8 GiB'], ['12', '均衡 12 GiB'], ['16', '宽裕 16 GiB'],
      ['soft_moe:16', '软分层 16 GiB（零读盘）'], ['soft_moe:12', '软分层 12 GiB（极限 2-bit）'], ['full', '完整常驻'],
    ];
    if ((mode === 'budget' || mode === 'soft_moe') && !options.some(([key]) => key === selected)) {
      const size = formatBytesGiB(st.memory_budget_bytes);
      options.push([selected, mode === 'soft_moe' ? (gib > 0 ? `软分层 ${size}` : '软分层常驻') : size]);
    }
    const kvSelected = st?.kv_mode === 'flash_kv' ? `flash_kv:${st.kv_quant || 'fp16'}` : st?.kv_mode || 'auto';
    const kvOptions = [['auto', '自动'], ['full', '全驻留'], ['flash_kv:fp16', 'Flash-KV (FP16)'], ['flash_kv:q8_0', 'Flash-KV (Q8)']];
    const badges = [visionBadge(st), kvBadge(st), softMoeBadge(st)].filter(Boolean);
    const cache = info?.expertCache;
    const model = profiles.has(info?.model) ? info.model :
      data?.imported_models?.find(route => profiles.has(route.model))?.model;
    return `<div class="native-memory">
      <select aria-label="内存模式" data-native-memory ${busyAction || st?.busy ? 'disabled' : ''}>
        ${options.map(([key, label]) => `<option value="${escapeHtml(key)}" ${selected === key ? 'selected' : ''}>${escapeHtml(label)}</option>`).join('')}
      </select>
      <label>KV 缓存
        <select data-native-kv title="更改策略会重新加载当前模型" ${busyAction || st?.busy ? 'disabled' : ''}>
          ${kvOptions.map(([key, label]) => `<option value="${key}" ${kvSelected === key ? 'selected' : ''}>${label}</option>`).join('')}
        </select>
      </label>
      ${badges.map(badge => `<span>${escapeHtml(badge)}</span>`).join('')}
      ${busyAction === 'memory' || busyAction === 'kv' ? '<small>应用中…</small>' : cache?.dynamic && cache.hitRateLabel !== '—' ? `<small>命中 ${cache.hitRateLabel}</small>` : ''}
      ${accountCard ? slimButtonHtml(model, true) : ''}
    </div>`;
  }

  document.addEventListener('change', async event => {
    const el = event.target.closest('[data-native-memory], [data-native-kv]');
    if (!el || busyAction || data?.status?.busy) return;
    const isKV = el.hasAttribute('data-native-kv');
    busyAction = isKV ? 'kv' : 'memory';
    const settings = isKV ? kvSettings(...el.value.split(':')) : memorySettings(el.value);
    rerenderActiveViews();
    try {
      const status = await api('native/autopilot', 'POST', settings);
      acceptStatus({ ...data, running: true, status });
      const confirmed = status?.kv_mode === settings.kv_mode && status?.kv_quant === settings.kv_quant;
      toast(isKV ? (confirmed ? 'KV 缓存策略已更新' : '引擎未确认 KV 缓存策略') : '内存模式已更新');
    } catch (err) {
      toast(err.message);
      await fetchStatusLite().catch(() => null);
    } finally {
      busyAction = '';
      rerenderActiveViews();
    }
  });

  function openSlimDialog(model) {
    const slim = profiles.get(model);
    const rawSlim = rawProfiles.get(model) || {};
    if (!slim || document.querySelector('.native-slim-dialog')) return;
    const initialEst = estimateSlimPreset(rawSlim, 0.625, true);
    const dialog = document.createElement('dialog');
    dialog.className = 'native-slim-dialog';
    dialog.setAttribute('aria-labelledby', 'native-slim-title');
    dialog.innerHTML = `<div class="dialog-head"><h2 id="native-slim-title">生成精简版</h2></div>
      <div class="dialog-fields">
        <strong>${escapeHtml(model)}</strong>
        <label class="field"><span>精简档位</span>
          <select aria-label="精简档位" data-keep-ratio>
            <option value="0.625" selected>均衡高保真（推荐 · 保留 62.5%，跨领域更稳）</option>
            <option value="0.5">紧凑省显存（保留 50%，适合固定单一用途）</option>
          </select>
        </label>
        <table><thead><tr><th>对比</th><th>原模型</th><th>精简版（预计）</th></tr></thead>
          <tbody><tr><th>运行显存</th><td>${slim.currentGpuLabel}</td><td data-est-gpu>${initialEst.gpuLabel}</td></tr>
          <tr><th>文件体积</th><td data-original>—</td><td data-estimate>${initialEst.fileLabel}</td></tr></tbody>
        </table>
        <label class="check-field"><input type="checkbox" checked>共享原模型词表（<span data-share-hint>${initialEst.fileLabel === '—' ? '节省空间' : '仅占约 ' + initialEst.fileLabel + ' 内置盘空间'}</span>，推荐）</label>
        <p data-dependency>使用精简版时，原模型文件需保留在原位置。</p>
        <p>${slim.ready ? '' : '日常使用记录还较少。'}精简后跨领域质量可能下降，原模型不受影响。</p>
        <progress max="1" hidden aria-label="生成进度"></progress>
        <p role="status" aria-live="polite"></p>
      </div>
      <div class="dialog-footer"><button class="button" data-dismiss>关闭</button>
        <button class="button primary" data-start>生成精简版</button></div>`;
    document.body.append(dialog);
    const find = selector => dialog.querySelector(selector);
    const ratioSelect = find('[data-keep-ratio]');
    const share = find('input');
    const start = find('[data-start]');
    const dismiss = find('[data-dismiss]');
    const message = find('[role=status]');
    const progress = find('progress');
    let jobId = '';
    let pending = false;
    let timer;
    function refreshEstimate() {
      const ratio = Number(ratioSelect.value) || 0.625;
      const est = estimateSlimPreset(rawSlim, ratio, share.checked);
      const extEst = estimateSlimPreset(rawSlim, ratio, true);
      find('[data-est-gpu]').textContent = est.gpuLabel;
      find('[data-estimate]').textContent = est.fileLabel;
      find('[data-share-hint]').textContent = extEst.fileLabel === '—'
        ? '节省空间'
        : `仅占约 ${extEst.fileLabel} 内置盘空间`;
      find('[data-dependency]').hidden = !share.checked;
    }
    share.onchange = refreshEstimate;
    ratioSelect.onchange = refreshEstimate;

    function reset(text) {
      jobId = '';
      ratioSelect.disabled = share.disabled = start.disabled = dismiss.disabled = false;
      start.hidden = false;
      start.textContent = '生成精简版';
      progress.hidden = true;
      dismiss.textContent = '关闭';
      message.textContent = text;
    }

    async function update(method) {
      if (pending || !dialog.open) return;
      pending = true;
      clearTimeout(timer);
      start.disabled = share.disabled = ratioSelect.disabled = true;
      dismiss.disabled = true;
      if (method === 'POST') message.textContent = '正在准备…';
      try {
        const job = await api('native/prune', method, method === 'POST'
          ? { model, keep_ratio: Number(ratioSelect.value) || 0.625, external_ple: share.checked, output_name: '' } : undefined);
        if (!dialog.open) return;
        if ((jobId && job.id !== jobId) || (job.source_model && job.source_model !== model)) {
          reset('任务已变更，请重新确认。');
        } else if (job.state === 'running' || (job.state === 'done' && method !== 'GET')) {
          jobId = job.id;
          start.hidden = true;
          const cancelling = method === 'DELETE' || job.stage === 'cancelling';
          dismiss.disabled = cancelling;
          dismiss.textContent = cancelling ? '取消中…' : '取消生成';
          progress.hidden = false;
          progress.value = Math.min(1, Math.max(0, Number(job.progress) || 0));
          message.textContent = cancelling ? '正在取消…' : `正在生成 · ${formatFraction(progress.value)}`;
          timer = setTimeout(() => update('GET'), 1000);
        } else if (job.state === 'done' && job.output_model_id) {
          jobId = '';
          dialog.close();
          toast('精简版已加入模型库');
          await load(true);
        } else {
          reset(['cancelled', 'canceled'].includes(job.state) ? '已取消生成' : job.error || '未能生成精简版，请重试。');
        }
      } catch (err) {
        if (jobId) {
          message.textContent = method === 'DELETE' ? '未确认取消，请刷新进度。' : '进度暂时不可用，请重试。';
          dismiss.textContent = '关闭';
          start.hidden = start.disabled = dismiss.disabled = false;
          start.textContent = '刷新进度';
        } else reset(err.message);
      } finally {
        pending = false;
      }
    }

    start.onclick = () => update(jobId ? 'GET' : 'POST');
    dismiss.onclick = () => jobId && start.hidden ? update('DELETE') : dialog.close();
    dialog.oncancel = event => {
      if (pending || (jobId && start.hidden)) event.preventDefault();
    };
    dialog.onclose = () => {
      clearTimeout(timer);
      dialog.remove();
    };
    dialog.showModal();
    api('native/status').then(result => {
      const source = [...(result.models || []), ...(result.all_local || [])].find(item => item.id === model);
      find('[data-original]').textContent = formatBytesGiB(source?.size_bytes);
    }).catch(() => { /* File size is optional on older engines. */ });
  }

  function sidebarCardHtml() {
    const loading = loadingSummary(data);
    const info = residencySummary(data);
    if (loading && (!info || loading.layerTitle)) {
      const pct = loading.determinate ? ` ${Math.round(loading.progress * 100)}%` : '';
      const headText = `${loading.layerTitle || (loading.externalVolume ? '外置盘预热中' : '载入权重中')}${pct}`;
      const detailParts = [];
      if (loading.layerTitle) {
        if (loading.totalLayers) detailParts.push(`${loading.doneLayers} / ${loading.totalLayers} 层`);
      } else if (loading.totalBytes > 0) detailParts.push(`${loading.doneLabel} / ${loading.totalLabel}`);
      if (loading.speedLabel) detailParts.push(loading.speedLabel);
      const detailLine = detailParts.length ? `<small class="mono native-warm-meta">${escapeHtml(detailParts.join(' · '))}</small>` : '';
      return `<div class="native-resident-card is-loading" role="status" aria-live="polite">
        <div class="native-resident-info">
          <div class="native-resident-head"><span class="status-dot"></span><strong>${escapeHtml(headText)}</strong></div>
          <small class="mono" title="${escapeHtml(loading.model)}">${escapeHtml(loading.model)}</small>
          ${detailLine}
        </div>
        <progress class="native-warm-progress" max="1" ${loading.determinate ? `value="${loading.progress.toFixed(3)}"` : ''} aria-label="模型加载进度"></progress>
      </div>`;
    }
    if (!info) return '';
    const isExt = Boolean(data?.status?.external_volume);
    const unloading = busyAction === 'unload';
    const memText = info.gpuLabel && info.gpuLabel !== '—' ? ` ${info.gpuLabel}` : '';
    const extSuffix = isExt ? ' · 外置卷' : '';
    const btnText = unloading ? '释放中…' : (info.busy ? '推理中' : '释放');
    const titleTip = info.busy
      ? '本地模型正在生成回复'
      : isExt
        ? '数据位于外置卷，当前热权重已驻留统一内存；拔出外置盘前请先点击释放'
        : '卸载当前驻留模型并释放统一内存（拔外置硬盘前请先点击释放）';
    return `<div class="native-resident-card" role="status">
      <div class="native-resident-info">
        <div class="native-resident-head"><span class="status-dot"></span><strong>本机驻留${escapeHtml(memText)}</strong></div>
        <small class="mono" title="${escapeHtml(info.model + extSuffix)}">${escapeHtml(info.model + extSuffix)}</small>
      </div>
      <button type="button" class="button small native-resident-btn" data-native-action="unload" ${info.busy || Boolean(busyAction) ? 'disabled' : ''} title="${escapeHtml(titleTip)}">${btnText}</button>
      ${memoryControlsHtml()}
    </div>`;
  }

  function chatPillHtml(chatStreaming = false) {
    const loading = loadingSummary(data);
    const info = residencySummary(data);
    if (loading && (!info || loading.layerTitle)) {
      const pct = loading.determinate ? ` ${Math.round(loading.progress * 100)}%` : '';
      const spd = loading.speedLabel ? ` · ${loading.speedLabel}` : '';
      return `<span class="chat-resident-pill" title="${escapeHtml(loading.model)}">
        <span class="status-dot"></span>
        <span class="mono">${escapeHtml((loading.layerTitle || (loading.externalVolume ? '外置盘预热' : '载入中')) + pct + spd)}</span>
      </span>`;
    }
    if (!info) return '';
    const unloading = busyAction === 'unload';
    const disabled = Boolean(chatStreaming || info.busy || busyAction);
    const memText = info.gpuLabel && info.gpuLabel !== '—' ? info.gpuLabel : info.model;
    const btnText = unloading ? '释放中…' : '释放';
    return `<span class="chat-resident-pill" title="当前驻留于统一内存：${escapeHtml(info.model)}">
      <span class="status-dot"></span>
      <span class="mono">驻留 ${escapeHtml(memText)}</span>
      ${visionBadge(data.status) ? `<span>${visionBadge(data.status)}</span>` : ''}
      <button type="button" class="chat-resident-release" data-native-action="unload" ${disabled ? 'disabled' : ''} title="卸载模型并释放统一内存">${btnText}</button>
    </span>`;
  }

  function syncButtonHtml(small = false) {
    const syncing = busyAction === 'bootstrap';
    const cls = small ? 'button ghost small' : 'button';
    return `<button type="button" class="${cls}" data-native-action="bootstrap" ${busyAction ? 'disabled' : ''}>${icon('refresh')}${syncing ? '同步中…' : '同步本机模型'}</button>`;
  }

  function syncSlots() {
    const sideSlot = typeof $ === 'function' ? $('native-residency-slot') : null;
    if (sideSlot) {
      const markup = sidebarCardHtml();
      if (sideSlot.dataset.markup !== markup) {
        sideSlot.innerHTML = markup;
        sideSlot.dataset.markup = markup;
      }
    }
    const chatSlot = typeof $ === 'function' ? $('chat-native-slot') : null;
    if (chatSlot) {
      const streaming = Boolean(document.querySelector('#chat-stream-row'));
      chatSlot.innerHTML = chatPillHtml(streaming);
    }
  }

  function rerenderActiveViews() {
    syncSlots();
    if (typeof view !== 'undefined' && (view === 'models' || view === 'accounts') && typeof render === 'function') {
      render();
    }
  }

  async function handleAction(el) {
    const action = el.dataset.nativeAction;
    if (!action) return;

    if (action === 'slim') {
      if (!busyAction) openSlimDialog(el.dataset.model);
      return;
    }

    if (action === 'bootstrap') {
      if (busyAction) return;
      busyAction = 'bootstrap';
      rerenderActiveViews();
      try {
        const res = await api('native/bootstrap', 'POST', {});
        await Promise.all([load(true), fetchStatusLite().catch(() => null)]);
        const added = (res.added || []).length;
        const skipped = Number(res.skipped || 0);
        if (added > 0) toast(`已同步 ${added} 个本机模型${skipped ? `（跳过 ${skipped} 个已存在）` : ''}`);
        else if (skipped > 0) toast(`全部 ${skipped} 个本机模型已在模型库中`);
        else toast('未发现可导入的本机生成模型');
      } catch (e) {
        toast(e.message);
      } finally {
        busyAction = '';
        rerenderActiveViews();
      }
      return;
    }

    if (action === 'unload') {
      if (busyAction) return;
      busyAction = 'unload';
      rerenderActiveViews();
      try {
        await api('native/unload', 'POST', {});
        await fetchStatusLite().catch(() => null);
        toast('已释放本机模型内存');
      } catch (e) {
        toast(e.message);
      } finally {
        busyAction = '';
        rerenderActiveViews();
      }
    }
  }

  document.addEventListener('click', e => {
    const el = e.target.closest('[data-native-action]');
    if (el) handleAction(el);
  });

  window.MakoNative = {
    fetchLite: fetchStatusLite,
    accept: acceptStatus,
    refresh: async () => {
      try {
        await fetchStatusLite();
        if (window.MakoChat?.isMounted?.()) window.MakoChat.onStateUpdate();
      } catch { /* best-effort */ }
    },
    loadedModel: () => (data?.running ? (data?.status?.loaded_model || '') : ''),
    currentState: () => data,
    routeVision,
    residencyInfo: () => residencySummary(data),
    loadingInfo: () => loadingSummary(data),
    busyKind: () => busyAction,
    sidebarCardHtml,
    memoryControlsHtml,
    slimButtonHtml: modelExtrasHtml,
    chatPillHtml,
    syncButtonHtml,
  };
})();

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

  function residencySummary(statusData) {
    if (!statusData || typeof statusData !== 'object' || !statusData.running) return null;
    const st = statusData.status;
    if (!st || typeof st !== 'object') return null;
    const model = String(st.loaded_model || '').trim();
    if (!model) return null;
    return {
      model,
      gpuLabel: formatBytesGiB(st.gpu_bytes),
      busy: Boolean(st.busy),
      warming: Boolean(st.warming),
      pressure: memoryPressureBadge(st.memory_pressure),
    };
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      escapeHtml,
      formatBytesGiB,
      formatSpeed,
      formatMs,
      formatPercent,
      sourceLabel,
      memoryPressureBadge,
      specBadge,
      formatSpecFoot,
      residencySummary,
    };
    return;
  }

  let data = null;
  let busyAction = '';

  async function fetchStatusLite() {
    const res = await api('native/status?models=0');
    data = res;
    syncSlots();
    return res;
  }

  function sidebarCardHtml() {
    const info = residencySummary(data);
    if (!info) return '';
    const unloading = busyAction === 'unload';
    const memText = info.gpuLabel && info.gpuLabel !== '—' ? ` ${info.gpuLabel}` : '';
    const btnText = unloading ? '释放中…' : (info.busy ? '推理中' : '释放');
    const titleTip = info.busy
      ? '本地模型正在生成回复'
      : '卸载当前驻留模型并释放统一内存（拔外置硬盘前请先点击释放）';
    return `<div class="native-resident-card" role="status">
      <div class="native-resident-info">
        <div class="native-resident-head"><span class="status-dot"></span><strong>本机驻留${escapeHtml(memText)}</strong></div>
        <small class="mono" title="${escapeHtml(info.model)}">${escapeHtml(info.model)}</small>
      </div>
      <button type="button" class="button small native-resident-btn" data-native-action="unload" ${info.busy || Boolean(busyAction) ? 'disabled' : ''} title="${escapeHtml(titleTip)}">${btnText}</button>
    </div>`;
  }

  function chatPillHtml(chatStreaming = false) {
    const info = residencySummary(data);
    if (!info) return '';
    const unloading = busyAction === 'unload';
    const disabled = Boolean(chatStreaming || info.busy || busyAction);
    const memText = info.gpuLabel && info.gpuLabel !== '—' ? info.gpuLabel : info.model;
    const btnText = unloading ? '释放中…' : '释放';
    return `<span class="chat-resident-pill" title="当前驻留于统一内存：${escapeHtml(info.model)}">
      <span class="status-dot"></span>
      <span class="mono">驻留 ${escapeHtml(memText)}</span>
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
      sideSlot.innerHTML = sidebarCardHtml();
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

  window.ModelDockNative = {
    fetchLite: fetchStatusLite,
    accept: next => {
      data = next;
      syncSlots();
    },
    refresh: async () => {
      try {
        await fetchStatusLite();
        if (window.ModelDockChat?.isMounted?.()) window.ModelDockChat.onStateUpdate();
      } catch { /* best-effort */ }
    },
    loadedModel: () => (data?.running ? (data?.status?.loaded_model || '') : ''),
    residencyInfo: () => residencySummary(data),
    busyKind: () => busyAction,
    sidebarCardHtml,
    chatPillHtml,
    syncButtonHtml,
  };
})();

'use strict';
// Model Hub & resumable GGUF downloader dialog.
// Reuses app.js globals (api, toast, load) and neutral --ui-* styling tokens.
(() => {
  function escapeHtml(v) {
    return String(v ?? '').replace(/[&<>"']/g, c => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[c]));
  }

  function formatHubBytes(bytes) {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n < 0) return '—';
    if (n === 0) return '0 B';
    const tib = 1024 ** 4;
    const gib = 1024 ** 3;
    const mib = 1024 ** 2;
    if (n >= tib) return `${(n / tib).toFixed(2)} TiB`;
    if (n >= gib) {
      const val = n / gib;
      return `${val.toFixed(val >= 100 ? 0 : 1)} GiB`;
    }
    if (n >= mib) {
      const val = n / mib;
      return `${val.toFixed(val >= 100 ? 0 : 1)} MiB`;
    }
    if (n >= 1024) return `${Math.round(n / 1024)} KiB`;
    return `${Math.round(n)} B`;
  }

  function formatHubSpeed(bps) {
    const n = Number(bps);
    if (!Number.isFinite(n) || n <= 0) return '—';
    const gib = 1024 ** 3;
    const mib = 1024 ** 2;
    if (n >= gib) return `${(n / gib).toFixed(2)} GiB/s`;
    if (n >= mib) return `${(n / mib).toFixed(1)} MiB/s`;
    if (n >= 1024) return `${Math.round(n / 1024)} KiB/s`;
    return `${Math.round(n)} B/s`;
  }

  function buildMirrorURL(repo, filename, mirror = 'hf') {
    const cleanRepo = String(repo ?? '').trim();
    const cleanFile = String(filename ?? '').trim();
    if (!cleanRepo || !cleanFile) return '';
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/.test(cleanRepo) || cleanRepo.includes('..')) {
      return '';
    }
    if (
      cleanFile.length > 200 ||
      cleanFile.startsWith('.') ||
      cleanFile.includes('/') ||
      cleanFile.includes('\\') ||
      cleanFile.includes('..') ||
      !/\.gguf$/i.test(cleanFile) ||
      cleanFile.length <= 5
    ) {
      return '';
    }
    const host = mirror === 'hf-mirror' ? 'https://hf-mirror.com' : 'https://huggingface.co';
    return `${host}/${cleanRepo}/resolve/main/${encodeURIComponent(cleanFile)}`;
  }

  function formatVolumeOption(vol) {
    if (!vol || typeof vol !== 'object') return '';
    const label = String(vol.label || vol.path || '存储目录').trim();
    const free = Number(vol.free_bytes);
    if (Number.isFinite(free) && free > 0) {
      return `${label} · 剩余 ${formatHubBytes(free)}`;
    }
    return label;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
      buildMirrorURL,
      formatVolumeOption,
      formatHubBytes,
      formatHubSpeed,
      escapeHtml,
    };
    return;
  }

  const downloadSvg = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m0 0-4-4m4 4 4-4M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/></svg>';
  const closeSvg = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6"/></svg>';
  const folderSvg = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z"/></svg>';

  let hubState = null;
  let selectedDir = '';
  let selectedMirror = 'hf';
  let pollTimer = 0;
  let dialogEl = null;
  const prevJobStates = new Map();

  function buttonHtml(small = false) {
    return `<button type="button" class="button${small ? ' small' : ''}" data-hub-open>${downloadSvg}下载模型</button>`;
  }

  function jobStateMeta(state) {
    switch (state) {
      case 'running':
        return { label: '下载中', tone: '' };
      case 'paused':
        return { label: '已暂停', tone: 'paused' };
      case 'done':
        return { label: '已完成', tone: 'success' };
      case 'error':
        return { label: '失败', tone: 'error' };
      case 'cancelled':
        return { label: '已取消', tone: 'paused' };
      default:
        return { label: state || '未知', tone: 'paused' };
    }
  }

  function stopPoll() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = 0;
    }
  }

  function schedulePoll() {
    stopPoll();
    if (!dialogEl || !dialogEl.open) return;
    const hasRunning = (hubState?.jobs || []).some(j => j.state === 'running');
    if (hasRunning) {
      pollTimer = setTimeout(() => {
        pollTimer = 0;
        refreshState().catch(() => {});
      }, 1000);
    }
  }

  function renderVolumes() {
    if (!dialogEl || !hubState) return;
    const dirSelect = dialogEl.querySelector('[data-hub-dir]');
    if (!dirSelect) return;
    const vols = hubState.volumes || [];
    if (!selectedDir || !vols.some(v => v.path === selectedDir)) {
      selectedDir = vols[0]?.path || '';
    }
    const html = vols
      .map(v => `<option value="${escapeHtml(v.path)}" ${v.path === selectedDir ? 'selected' : ''}>${escapeHtml(formatVolumeOption(v))}</option>`)
      .join('');
    if (dirSelect.dataset.markup !== html) {
      dirSelect.innerHTML = html;
      dirSelect.dataset.markup = html;
    }
    dirSelect.value = selectedDir;
  }

  function renderMirror() {
    if (!dialogEl || !hubState) return;
    const mirrorSelect = dialogEl.querySelector('[data-hub-mirror]');
    if (!mirrorSelect) return;
    if (!selectedMirror) selectedMirror = hubState.mirror || 'hf';
    mirrorSelect.value = selectedMirror;
  }

  function renderJobs() {
    if (!dialogEl || !hubState) return;
    const section = dialogEl.querySelector('[data-hub-jobs-section]');
    const listEl = dialogEl.querySelector('[data-hub-jobs]');
    const countEl = dialogEl.querySelector('[data-hub-jobs-count]');
    if (!section || !listEl) return;

    const jobs = hubState.jobs || [];
    if (!jobs.length) {
      section.hidden = true;
      listEl.innerHTML = '';
      return;
    }
    section.hidden = false;
    if (countEl) {
      const running = jobs.filter(j => j.state === 'running').length;
      countEl.textContent = running > 0 ? `${running} 个进行中 · 共 ${jobs.length} 条` : `共 ${jobs.length} 条`;
    }

    listEl.innerHTML = jobs.map(j => {
      const meta = jobStateMeta(j.state);
      const total = Number(j.total_bytes) || 0;
      const done = Number(j.downloaded_bytes) || 0;
      const ratio = total > 0 ? Math.min(1, Math.max(0, done / total)) : 0;
      const pctText = total > 0 ? `${Math.round(ratio * 100)}%` : '';
      const sizeText = `${formatHubBytes(done)} / ${total > 0 ? formatHubBytes(total) : '—'}`;
      const speedText = j.state === 'running' ? formatHubSpeed(j.speed_bps) : '';
      const progressAttr = total > 0
        ? `max="1" value="${ratio.toFixed(4)}"`
        : (j.state === 'running' ? '' : 'max="1" value="0"');

      let actions = '';
      if (j.state === 'running') {
        actions = `<button type="button" class="button small" data-hub-pause="${escapeHtml(j.id)}">暂停</button>`
          + `<button type="button" class="button small danger" data-hub-cancel="${escapeHtml(j.id)}">取消</button>`;
      } else if (j.state === 'paused' || j.state === 'error') {
        actions = `<button type="button" class="button small primary" data-hub-resume="${escapeHtml(j.id)}">继续</button>`
          + `<button type="button" class="button small danger" data-hub-cancel="${escapeHtml(j.id)}">取消</button>`;
      } else {
        actions = `<button type="button" class="button small ghost" data-hub-cancel="${escapeHtml(j.id)}">清除</button>`;
      }

      return `<div class="hub-job">
        <div class="hub-job-top">
          <div class="hub-job-title">
            <div class="hub-job-title-row">
              <strong>${escapeHtml(j.name || j.filename)}</strong>
              <span class="tag ${meta.tone}">${escapeHtml(meta.label)}</span>
              ${j.external ? '<span class="tag">外置盘</span>' : ''}
            </div>
            <div class="hub-job-path">${escapeHtml(j.output_path || j.filename)}</div>
          </div>
          <div class="hub-job-actions">${actions}</div>
        </div>
        ${j.state === 'running' || j.state === 'paused' ? `<progress class="hub-progress" ${progressAttr} aria-label="下载进度"></progress>` : ''}
        <div class="hub-job-stats">
          <span>${escapeHtml(sizeText)}${pctText ? ` (${pctText})` : ''}</span>
          <span>${escapeHtml(speedText)}</span>
        </div>
        ${j.error ? `<div class="hub-job-error">${escapeHtml(j.error)}</div>` : ''}
      </div>`;
    }).join('');
  }

  function renderCatalog() {
    if (!dialogEl || !hubState) return;
    const listEl = dialogEl.querySelector('[data-hub-catalog]');
    if (!listEl) return;
    const jobs = hubState.jobs || [];
    const catalog = hubState.catalog || [];

    listEl.innerHTML = catalog.map(item => {
      const activeJob = jobs.find(j => j.filename === item.filename && j.state === 'running');
      const doneJob = jobs.find(j => j.filename === item.filename && j.state === 'done');
      const btnText = activeJob ? '下载中…' : (doneJob ? '重新下载' : '下载');
      return `<article class="hub-item">
        <div class="hub-item-info">
          <div class="hub-item-head">
            <strong>${escapeHtml(item.name)}</strong>
            <span class="tag">${escapeHtml(item.params)}</span>
            <span class="tag">${escapeHtml(item.quant)}</span>
            <span class="tag">约 ${escapeHtml(formatHubBytes(item.est_bytes))}</span>
            <span class="tag">建议 ${escapeHtml(item.min_ram_gib)} GB 内存</span>
            ${item.recommended_external ? '<span class="tag warning">外置盘推荐</span>' : ''}
          </div>
          <p class="hub-item-summary">${escapeHtml(item.summary)}</p>
          <div class="hub-item-file">${escapeHtml(item.hf_repo)} / ${escapeHtml(item.filename)}</div>
        </div>
        <div class="hub-item-action">
          <button type="button" class="button small primary" data-hub-download-id="${escapeHtml(item.id)}" ${activeJob ? 'disabled' : ''}>${escapeHtml(btnText)}</button>
        </div>
      </article>`;
    }).join('');
  }

  function handleCompletedTransitions(jobs) {
    let newlyDone = false;
    for (const j of jobs || []) {
      const prev = prevJobStates.get(j.id);
      if (prev === 'running' && j.state === 'done') {
        newlyDone = true;
      }
      prevJobStates.set(j.id, j.state);
    }
    if (newlyDone) {
      if (typeof toast === 'function') toast('模型已下载并加入模型库');
      if (typeof load === 'function') load(true);
    }
  }

  async function refreshState() {
    const next = await api('hub/state');
    const firstLoad = !hubState;
    hubState = next;
    if (firstLoad && next.mirror) {
      selectedMirror = next.mirror;
    }
    handleCompletedTransitions(next.jobs);
    renderVolumes();
    renderMirror();
    renderJobs();
    renderCatalog();
    schedulePoll();
    return next;
  }

  async function startDownload(payload) {
    const body = {
      ...payload,
      mirror: payload.mirror || selectedMirror || 'hf',
      target_dir: payload.target_dir || selectedDir || '',
    };
    const job = await api('hub/download', 'POST', body);
    prevJobStates.set(job.id, job.state);
    await refreshState();
    return job;
  }

  function setInlineError(selector, msg) {
    if (!dialogEl) return;
    const el = dialogEl.querySelector(selector);
    if (!el) return;
    if (msg) {
      el.textContent = msg;
      el.hidden = false;
    } else {
      el.textContent = '';
      el.hidden = true;
    }
  }

  function buildDialog() {
    const dialog = document.createElement('dialog');
    dialog.className = 'hub-dialog';
    dialog.tabIndex = -1;
    dialog.setAttribute('aria-labelledby', 'hub-dialog-title');
    const hasNativePicker = Boolean(window.webkit?.messageHandlers?.native);
    const pickBtnHtml = hasNativePicker
      ? `<button type="button" class="button small" data-hub-pick-dir-btn>${folderSvg}选择文件夹…</button>`
      : '';
    dialog.innerHTML = `<div class="dialog-head">
      <div>
        <div class="eyebrow">LOCAL MODEL HUB</div>
        <h2 id="hub-dialog-title">下载本地 GGUF 模型</h2>
      </div>
      <button type="button" class="icon-button" data-hub-close aria-label="关闭">${closeSvg}</button>
    </div>
    <div class="hub-body">
      <div class="hub-controls">
        <label class="field">
          <span>存储位置</span>
          <select data-hub-dir aria-label="存储位置"><option>正在检测磁盘…</option></select>
        </label>
        <label class="field">
          <span>下载源</span>
          <select data-hub-mirror aria-label="下载源">
            <option value="hf">HuggingFace 官方 (huggingface.co)</option>
            <option value="hf-mirror">国内镜像 (hf-mirror.com)</option>
          </select>
        </label>
        <div class="hub-add-dir">
          ${pickBtnHtml}
          <input type="text" data-hub-add-dir-input placeholder="添加自定义模型目录，例如 /Volumes/MySSD/MakoModels" autocomplete="off" spellcheck="false">
          <button type="button" class="button small" data-hub-add-dir-btn>添加目录</button>
        </div>
        <div class="hub-inline-error" data-hub-dir-error role="alert" hidden></div>
      </div>

      <section class="hub-section" data-hub-jobs-section hidden>
        <div class="hub-section-head">
          <h3>下载任务</h3>
          <span data-hub-jobs-count></span>
        </div>
        <div class="hub-jobs" data-hub-jobs></div>
      </section>

      <section class="hub-section">
        <div class="hub-section-head">
          <h3>常用 Mac 实测 GGUF 模型</h3>
          <span>支持断点续传 · 下载完成后自动加入模型库</span>
        </div>
        <div class="hub-catalog" data-hub-catalog>
          <div class="hub-loading">正在加载模型目录…</div>
        </div>
      </section>

      <details class="hub-custom">
        <summary>自定义 GGUF 下载（HuggingFace 仓库或 HTTPS 链接）</summary>
        <form class="hub-custom-form" data-hub-custom-form>
          <div class="hub-custom-grid">
            <label class="field">
              <span>HuggingFace 仓库（owner/repo）</span>
              <input type="text" name="hf_repo" placeholder="例如 Qwen/Qwen3-8B-GGUF" autocomplete="off" spellcheck="false">
            </label>
            <label class="field">
              <span>GGUF 文件名</span>
              <input type="text" name="filename" placeholder="例如 Qwen3-8B-Q4_K_M.gguf" autocomplete="off" spellcheck="false">
            </label>
          </div>
          <label class="field">
            <span>或直接填写 HTTPS 下载地址（可选）</span>
            <input type="url" name="url" placeholder="https://huggingface.co/.../model.gguf" autocomplete="off" spellcheck="false">
          </label>
          <div class="hub-custom-grid">
            <label class="field">
              <span>显示名称（可选）</span>
              <input type="text" name="display_name" placeholder="留空则使用文件名" autocomplete="off">
            </label>
            <label class="field">
              <span>SHA-256 校验和（可选）</span>
              <input type="text" name="sha256" placeholder="64 位十六进制" autocomplete="off" spellcheck="false">
            </label>
          </div>
          <div class="hub-inline-error" data-hub-custom-error role="alert" hidden></div>
          <div class="hub-custom-actions">
            <span class="hub-custom-hint">仅支持 .gguf 文件，将保存至上方所选存储位置。</span>
            <button type="submit" class="button small primary" data-hub-custom-submit>开始下载</button>
          </div>
        </form>
      </details>
    </div>
    <div class="dialog-footer">
      <span class="hub-footer-note">支持外置盘存放大模型，暂停后保留 .part 临时文件以便续传。</span>
      <button type="button" class="button" data-hub-close>关闭</button>
    </div>`;

    dialog.addEventListener('change', e => {
      if (e.target.matches('[data-hub-dir]')) {
        selectedDir = e.target.value;
      } else if (e.target.matches('[data-hub-mirror]')) {
        selectedMirror = e.target.value;
      }
    });

    async function addAndSelectDir(rawPath, triggerBtn, clearInput) {
      setInlineError('[data-hub-dir-error]', '');
      if (triggerBtn) triggerBtn.disabled = true;
      try {
        const res = await api('hub/dirs', 'POST', { path: rawPath });
        if (hubState) {
          hubState.extra_dirs = res.extra_dirs || [];
          hubState.volumes = res.volumes || [];
        }
        selectedDir = res.added || rawPath.replace(/\/+$/, '') || rawPath;
        if (clearInput) {
          const input = dialog.querySelector('[data-hub-add-dir-input]');
          if (input) input.value = '';
        }
        renderVolumes();
        if (typeof toast === 'function') toast('已切换模型存储目录');
      } catch (err) {
        setInlineError('[data-hub-dir-error]', err.message);
      } finally {
        if (triggerBtn) triggerBtn.disabled = false;
      }
    }

    dialog.addEventListener('click', async e => {
      const closeBtn = e.target.closest('[data-hub-close]');
      if (closeBtn) {
        dialog.close();
        return;
      }

      const pickDirBtn = e.target.closest('[data-hub-pick-dir-btn]');
      if (pickDirBtn) {
        const bridge = window.webkit?.messageHandlers?.native;
        if (!bridge) return;
        setInlineError('[data-hub-dir-error]', '');
        pickDirBtn.disabled = true;
        let pickedPath = '';
        try {
          const picked = await bridge.postMessage({ action: 'pick-directory' });
          pickedPath = String(picked?.path || '').trim();
        } catch (err) {
          setInlineError('[data-hub-dir-error]', err?.message || '无法打开文件夹选择器');
          pickDirBtn.disabled = false;
          return;
        }
        if (!pickedPath) {
          pickDirBtn.disabled = false;
          return;
        }
        await addAndSelectDir(pickedPath, pickDirBtn, false);
        return;
      }

      const addDirBtn = e.target.closest('[data-hub-add-dir-btn]');
      if (addDirBtn) {
        const input = dialog.querySelector('[data-hub-add-dir-input]');
        const rawPath = (input?.value || '').trim();
        if (!rawPath) {
          setInlineError('[data-hub-dir-error]', '请填写绝对目录路径（以 / 开头）');
          return;
        }
        await addAndSelectDir(rawPath, addDirBtn, true);
        return;
      }

      const dlBtn = e.target.closest('[data-hub-download-id]');
      if (dlBtn) {
        const id = dlBtn.dataset.hubDownloadId;
        const item = (hubState?.catalog || []).find(c => c.id === id);
        if (!item) return;
        setInlineError('[data-hub-dir-error]', '');
        dlBtn.disabled = true;
        try {
          await startDownload({
            hf_repo: item.hf_repo,
            filename: item.filename,
            display_name: item.name,
          });
          if (typeof toast === 'function') toast(`已开始下载 ${item.name}`);
        } catch (err) {
          setInlineError('[data-hub-dir-error]', err.message);
          dlBtn.disabled = false;
        }
        return;
      }

      const pauseBtn = e.target.closest('[data-hub-pause]');
      if (pauseBtn) {
        const id = pauseBtn.dataset.hubPause;
        pauseBtn.disabled = true;
        try {
          await api('hub/cancel', 'POST', { id, delete_part: false });
          await refreshState();
        } catch (err) {
          if (typeof toast === 'function') toast(err.message);
          pauseBtn.disabled = false;
        }
        return;
      }

      const cancelBtn = e.target.closest('[data-hub-cancel]');
      if (cancelBtn) {
        const id = cancelBtn.dataset.hubCancel;
        cancelBtn.disabled = true;
        try {
          await api('hub/cancel', 'POST', { id, delete_part: true });
          await refreshState();
        } catch (err) {
          if (typeof toast === 'function') toast(err.message);
          cancelBtn.disabled = false;
        }
        return;
      }

      const resumeBtn = e.target.closest('[data-hub-resume]');
      if (resumeBtn) {
        const id = resumeBtn.dataset.hubResume;
        const job = (hubState?.jobs || []).find(j => j.id === id);
        if (!job) return;
        resumeBtn.disabled = true;
        try {
          await startDownload({
            url: job.hf_repo ? '' : job.url,
            hf_repo: job.hf_repo || '',
            filename: job.filename,
            mirror: job.mirror || selectedMirror,
            target_dir: job.target_dir,
            sha256: job.sha256 || '',
            display_name: job.name,
          });
        } catch (err) {
          if (typeof toast === 'function') toast(err.message);
          resumeBtn.disabled = false;
        }
      }
    });

    const customForm = dialog.querySelector('[data-hub-custom-form]');
    customForm.addEventListener('submit', async e => {
      e.preventDefault();
      const submitBtn = dialog.querySelector('[data-hub-custom-submit]');
      const fd = new FormData(customForm);
      const payload = {
        hf_repo: String(fd.get('hf_repo') || '').trim(),
        filename: String(fd.get('filename') || '').trim(),
        url: String(fd.get('url') || '').trim(),
        display_name: String(fd.get('display_name') || '').trim(),
        sha256: String(fd.get('sha256') || '').trim(),
      };
      if (!payload.url && (!payload.hf_repo || !payload.filename)) {
        setInlineError('[data-hub-custom-error]', '请填写 HTTPS 下载地址，或同时填写 HuggingFace 仓库与 GGUF 文件名。');
        return;
      }
      setInlineError('[data-hub-custom-error]', '');
      submitBtn.disabled = true;
      try {
        await startDownload(payload);
        customForm.reset();
        if (typeof toast === 'function') toast('已开始下载自定义模型');
      } catch (err) {
        setInlineError('[data-hub-custom-error]', err.message);
      } finally {
        submitBtn.disabled = false;
      }
    });

    dialog.addEventListener('close', () => {
      stopPoll();
      dialog.remove();
      if (dialogEl === dialog) dialogEl = null;
    });

    return dialog;
  }

  async function openDialog() {
    if (dialogEl && dialogEl.open) return;
    dialogEl = buildDialog();
    document.body.append(dialogEl);
    dialogEl.showModal();
    dialogEl.focus({ preventScroll: true });
    try {
      await refreshState();
    } catch (err) {
      setInlineError('[data-hub-dir-error]', err.message || '无法加载模型中心状态');
    }
  }

  document.addEventListener('click', e => {
    const btn = e.target.closest('[data-hub-open]');
    if (btn) openDialog();
  });

  window.MakoHub = {
    buttonHtml,
    openDialog,
  };
})();

'use strict';
// Runs in <head>, before styles and page content, so the first paint uses the saved mode.
(() => {
  const valid = value => ['system', 'light', 'dark'].includes(value);
  const root = document.documentElement;
  if (typeof location !== 'undefined' && location && typeof location.search === 'string') {
    const embedMode = new URLSearchParams(location.search).get('embed');
    if (embedMode === 'chat') root.dataset.embed = 'chat';
  }
  const storageKey = root.dataset?.themeStorageKey || 'mako-theme';
  const media = matchMedia('(prefers-color-scheme: dark)');
  const bridge = window.webkit?.messageHandlers?.native;
  let preference = 'system', revision = 0, paintRevision = 0;
  try { const stored = localStorage.getItem(storageKey); if (valid(stored)) preference = stored; } catch {}
  // AppKit persists the same preference and supplies it before the document starts.
  const nativeBoot = window.DesktopNativeTheme ?? window.MakoNativeTheme;
  if (valid(nativeBoot)) preference = nativeBoot;

  function paint(mode) {
    if (root.dataset.colorMode && root.dataset.colorMode !== mode) {
      const current = ++paintRevision;
      root.classList.add('theme-changing');
      requestAnimationFrame(() => requestAnimationFrame(() => {
        if (current === paintRevision) root.classList.remove('theme-changing');
      }));
    }
    root.dataset.colorMode = mode;
    root.dataset.themePreference = preference;
    document.querySelector('meta[name="color-scheme"]')?.setAttribute('content', mode);
    const control = document.getElementById('theme-preference');
    if (control) control.value = preference;
  }
  function apply() {
    const current = ++revision;
    paint(preference === 'system' ? (media.matches ? 'dark' : 'light') : preference);
    if (!bridge) return;
    // When leaving a forced AppKit appearance, its media query may still reflect the
    // previous mode. The native reply supplies the newly inherited system mode.
    bridge.postMessage({action: 'appearance', preference}).then(reply => {
      if (current === revision && preference === 'system' && ['light', 'dark'].includes(reply?.mode)) paint(reply.mode);
    }).catch(() => {});
  }
  function choose(value) {
    if (!valid(value)) return;
    preference = value;
    try { localStorage.setItem(storageKey, value); } catch {}
    apply();
  }
  window.DesktopAppearance = { set: choose };
  apply();
  document.addEventListener('DOMContentLoaded', () => paint(root.dataset.colorMode), {once: true});
  document.addEventListener('change', event => {
    if (event.target.id === 'theme-preference') choose(event.target.value);
  });
  media.addEventListener('change', () => { if (preference === 'system') apply(); });
  addEventListener('storage', event => {
    if (event.key === storageKey) choose(valid(event.newValue) ? event.newValue : 'system');
  });
})();

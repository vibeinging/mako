'use strict';
// WKWebView has no Electron drag-region support. Send geometry only to AppKit.
(() => {
  const bridge = window.webkit?.messageHandlers?.native;
  if (!bridge) return;
  let scheduled = false;
  const rect = element => {
    const r = element.getBoundingClientRect();
    return r.width > 0 && r.height > 0 ? {x:r.x,y:r.y,width:r.width,height:r.height} : null;
  };
  const controls = 'button,a,input,select,textarea,[contenteditable="true"],[role="button"],[data-window-no-drag]';
  function update() {
    scheduled = false;
    const targets = [...document.querySelectorAll('[data-window-drag]')];
    const regions = targets.map(rect).filter(Boolean);
    const exclusions = [...new Set(targets.flatMap(el=>[...el.querySelectorAll(controls)])),
      ...document.querySelectorAll('dialog[open]')].map(rect).filter(Boolean);
    bridge.postMessage({action:'drag-regions',viewport:{width:innerWidth,height:innerHeight},regions,exclusions}).catch(()=>{});
  }
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(update);
  }
  const resize = new ResizeObserver(schedule);
  document.querySelectorAll('[data-window-drag]').forEach(el=>resize.observe(el));
  new MutationObserver(schedule).observe(document.body,{subtree:true,childList:true,attributes:true,attributeFilter:['open','hidden','class']});
  addEventListener('resize',schedule);
  addEventListener('scroll',schedule,true);
  addEventListener('pageshow',schedule);
  schedule();
})();

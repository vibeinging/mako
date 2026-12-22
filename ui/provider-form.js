'use strict';
(function(root){
  const normalize = value => String(value || '').trim().replace(/\/+$/, '');
  function matchPreset(presets, account) {
    if (presets[account.preset_id]) return account.preset_id;
    const ids = Object.keys(presets);
    return ids.find(id => presets[id].name === account.provider &&
      presets[id].protocol === account.protocol && normalize(presets[id].url) === normalize(account.base_url)) ||
      ids.find(id => presets[id].name === account.provider && presets[id].protocol === account.protocol) || 'custom';
  }
  function nextBaseURL(current, previous, next) {
    // A template change must not silently replace a dedicated workspace URL.
    return !normalize(current) || normalize(current) === normalize(previous?.url) ? next.url : current;
  }
  const api = {matchPreset, nextBaseURL, normalize};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ModelDockProviders = api;
})(globalThis);

const {test} = require('node:test');
const assert = require('node:assert/strict');
const {matchPreset,nextBaseURL} = require('../ui/app/provider-form.js');
const presets = Object.fromEntries(require('../pkg/makocore/providers.json').map(p=>[p.id,p]));

test('dedicated URL survives template selection; defaults still follow a new template',()=>{
  const dedicated = 'https://workspace.example.com/accelerated/v1';
  assert.equal(nextBaseURL(dedicated,presets.bailian,presets.zai),dedicated);
  assert.equal(nextBaseURL(presets.bailian.url+'/',presets.bailian,presets.zai),presets.zai.url);
  assert.equal(nextBaseURL('',presets.custom,presets.zai),presets.zai.url);
});

test('editing retains the selected template independently of its custom URL',()=>{
  const dedicated = 'https://workspace.example.com/responses/v1';
  assert.equal(matchPreset(presets,{preset_id:'zai-responses',provider:'Z.ai Coding Plan',protocol:'openai',base_url:dedicated}),'zai-responses');
  assert.equal(matchPreset(presets,{provider:'百炼',protocol:'openai',base_url:dedicated}),'bailian');
  assert.equal(matchPreset(presets,{provider:'百炼',protocol:'openai',base_url:presets['bailian-sg'].url+'/'}),'bailian-sg');
  assert.equal(matchPreset(presets,{preset_id:'retired-preset',provider:'My Provider',protocol:'openai',base_url:dedicated}),'custom');
});

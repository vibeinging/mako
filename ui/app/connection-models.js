'use strict';
let pickerModels=[],pickerSelected=new Set(),pickerAccount='',pickerQuery='',pickerVersion=0,pickerBusy=false,pickerLoading=false,pickerAbort=null;

function openModelPicker(accountID=''){
  if(!accounts().length){openEditor('account');return}
  pickerAccount=accounts().some(a=>a.id===accountID)?accountID:accounts()[0].id;
  $('picker-account').innerHTML=accounts().map(a=>`<option value="${h(a.id)}" ${a.id===pickerAccount?'selected':''}>${h(a.provider+' / '+a.name)}</option>`).join('');
  $('picker-search').value='';pickerQuery='';pickerSelected=new Set();
  if(!$('model-picker').open)$('model-picker').showModal();
  hydrateIcons();fetchPickerModels();
}

function pickerExisting(){return new Set(routes().filter(r=>r.account_id===pickerAccount).map(r=>r.model))}
function visiblePickerModels(){return pickerModels.filter(m=>(m.name+' '+m.id).toLowerCase().includes(pickerQuery.toLowerCase()))}
function renderPicker(){
  const focusedModel=document.activeElement?.dataset?.modelId;
  const existing=pickerExisting(),visible=visiblePickerModels();
  if(pickerLoading)$('picker-list').innerHTML='<div class="picker-empty" role="status">正在从厂商获取模型列表…</div>';
  else if(!visible.length)$('picker-list').innerHTML=`<div class="picker-empty">${pickerModels.length?'没有匹配的模型，请换个关键词。':'当前没有模型可选。你也可以手动添加模型 ID。'}</div>`;
  else $('picker-list').innerHTML=visible.map(m=>`<label class="model-option${existing.has(m.id)?' already-added':''}"><input type="checkbox" data-model-id="${h(m.id)}" ${pickerSelected.has(m.id)?'checked':''} ${existing.has(m.id)||pickerBusy?'disabled':''}><span><strong>${h(m.name)}</strong><code>${h(m.id)}</code></span>${existing.has(m.id)?'<span class="tag">已添加</span>':''}</label>`).join('');
  const eligible=visible.filter(m=>!existing.has(m.id)),chosen=eligible.filter(m=>pickerSelected.has(m.id)).length;
  $('picker-all').checked=eligible.length>0&&chosen===eligible.length;
  $('picker-all').indeterminate=chosen>0&&chosen<eligible.length;
  $('picker-all').disabled=pickerLoading||pickerBusy||eligible.length===0;
  $('picker-count').textContent=`已选择 ${pickerSelected.size} 个 · ${pickerModels.length} 个模型`;
  $('picker-add').disabled=pickerSelected.size===0||pickerBusy||pickerLoading;
  $('picker-add').textContent=pickerBusy?'正在添加…':`添加所选模型${pickerSelected.size?'（'+pickerSelected.size+'）':''}`;
  $('picker-retry').disabled=pickerBusy||pickerLoading;
  $('picker-account').disabled=pickerBusy;
  $('picker-manual').disabled=pickerBusy;
  if(focusedModel&&!pickerBusy){const input=Array.from($('picker-list').querySelectorAll('[data-model-id]')).find(el=>el.dataset.modelId===focusedModel);input?.focus({preventScroll:true})}
}

async function fetchPickerModels(){
  pickerAbort?.abort();const controller=new AbortController();pickerAbort=controller;
  const version=++pickerVersion,selectedAccount=pickerAccount;
  pickerModels=[];pickerSelected=new Set();pickerLoading=true;$('picker-error').hidden=true;$('picker-info').hidden=true;renderPicker();
  const timer=setTimeout(()=>controller.abort(),35000);
  try{
    const result=await api('discover','POST',{account_id:selectedAccount},controller.signal);
    if(version!==pickerVersion||!$('model-picker').open)return;
    pickerModels=result.data;
    if(result.warning){$('picker-info').textContent=result.warning;$('picker-info').hidden=false}
  }catch(e){
    if(version!==pickerVersion||!$('model-picker').open)return;
    $('picker-error').textContent=e.name==='AbortError'?'获取模型列表已取消或超时，可重试或手动添加。':e.message;$('picker-error').hidden=false;
  }finally{clearTimeout(timer);if(version===pickerVersion){pickerLoading=false;renderPicker()}}
}

$('picker-account').addEventListener('change',()=>{pickerAccount=$('picker-account').value;fetchPickerModels()});
$('picker-search').addEventListener('input',()=>{pickerQuery=$('picker-search').value;renderPicker()});
$('picker-retry').addEventListener('click',fetchPickerModels);
$('model-picker').addEventListener('change',e=>{
  if(!e.target.hasAttribute('data-model-id'))return;
  const id=e.target.dataset.modelId;
  if(e.target.checked){if(pickerSelected.size>=500){e.target.checked=false;toast('一次最多选择 500 个模型');return}pickerSelected.add(id)}else pickerSelected.delete(id);
  renderPicker();
});
$('picker-all').addEventListener('change',()=>{
  const checked=$('picker-all').checked,existing=pickerExisting();let limited=false;
  visiblePickerModels().filter(m=>!existing.has(m.id)).forEach(m=>{if(!checked)pickerSelected.delete(m.id);else if(pickerSelected.size<500)pickerSelected.add(m.id);else limited=true});
  renderPicker();if(limited)toast('一次最多选择 500 个模型');
});
$('picker-add').addEventListener('click',async()=>{
  if(pickerBusy||!pickerSelected.size)return;pickerBusy=true;$('picker-error').hidden=true;renderPicker();
  const accountID=pickerAccount,models=pickerModels.filter(m=>pickerSelected.has(m.id));
  try{const result=await api('import-models','POST',{account_id:accountID,models});$('model-picker').close();await load(true);navigate('models');toast(`已添加 ${result.added.length} 个模型${result.skipped?'，'+result.skipped+' 个已存在':''}`)}
  catch(e){$('picker-error').textContent=e.message;$('picker-error').hidden=false}
  finally{pickerBusy=false;renderPicker()}
});
$('picker-manual').addEventListener('click',()=>{if(pickerBusy)return;const id=pickerAccount;$('model-picker').close();openEditor('route','',id)});
document.querySelectorAll('[data-picker-close]').forEach(button=>button.addEventListener('click',()=>{if(!pickerBusy)$('model-picker').close()}));
$('model-picker').addEventListener('cancel',e=>{if(pickerBusy)e.preventDefault()});
$('model-picker').addEventListener('close',()=>{pickerVersion++;pickerAbort?.abort();pickerLoading=false;pickerSelected.clear()});

$('picker-form').addEventListener('submit',e=>e.preventDefault());

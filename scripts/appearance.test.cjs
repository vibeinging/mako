const {test}=require('node:test');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const fs=require('node:fs');
const source=fs.readFileSync(new URL('../ui/appearance.js','file://'+__filename),'utf8');
function page({saved=null,native,systemDark=false,blocked=false,bridge=false}={}){
 const values=new Map(saved==null?[]:[['modeldock-theme',saved]]),listeners={},mediaListeners={},requests=[];
 const select={id:'theme-preference',value:''},root={dataset:{},classList:{add(){},remove(){}}},meta={setAttribute(_,value){this.content=value}};
 const media={matches:systemDark,addEventListener(type,handler){mediaListeners[type]=handler}};
 const window={ModelDockNativeTheme:native};if(bridge)window.webkit={messageHandlers:{native:{postMessage(body){return new Promise(resolve=>requests.push({body,resolve}))}}}};
 vm.runInNewContext(source,{requestAnimationFrame:callback=>callback(),window,document:{documentElement:root,querySelector:()=>meta,getElementById:()=>select,addEventListener(type,handler){listeners[type]=handler}},matchMedia:()=>media,localStorage:{getItem:key=>{if(blocked)throw Error('blocked');return values.get(key)||null},setItem:(key,value)=>{if(blocked)throw Error('blocked');values.set(key,value)}},addEventListener(type,handler){listeners[type]=handler}});
 return {root,meta,requests,values,select,ready(){listeners.DOMContentLoaded()},choose(value){select.value=value;listeners.change({target:select})},system(dark){media.matches=dark;mediaListeners.change()},storage(value){listeners.storage({key:'modeldock-theme',newValue:value})}};
}
test('first paint follows saved theme and native startup preference',()=>{
 const p=page({saved:'dark'});assert.equal(p.root.dataset.colorMode,'dark');assert.equal(p.meta.content,'dark');p.ready();assert.equal(p.select.value,'dark');
 assert.equal(page({saved:'light',native:'dark'}).root.dataset.colorMode,'dark');
 assert.equal(page({saved:'invalid',systemDark:true}).root.dataset.themePreference,'system');
});
test('manual choice persists and is independent of system changes',()=>{
 const p=page();p.choose('dark');p.system(false);assert.equal(p.root.dataset.colorMode,'dark');assert.equal(p.values.get('modeldock-theme'),'dark');
 p.choose('light');p.system(true);assert.equal(p.root.dataset.colorMode,'light');
 p.choose('system');assert.equal(p.root.dataset.colorMode,'dark');p.system(false);assert.equal(p.root.dataset.colorMode,'light');
});
test('storage failure does not block rendering or theme changes',()=>{
 const p=page({blocked:true,systemDark:true});assert.equal(p.root.dataset.colorMode,'dark');p.choose('light');assert.equal(p.root.dataset.colorMode,'light');
});
test('native system reply corrects old forced appearance; stale replies are ignored',async()=>{
 const p=page({bridge:true,systemDark:true});p.choose('system');const system=p.requests.at(-1);system.resolve({mode:'light'});await Promise.resolve();assert.equal(p.root.dataset.colorMode,'light');
 p.choose('system');const stale=p.requests.at(-1);p.choose('dark');stale.resolve({mode:'light'});await Promise.resolve();assert.equal(p.root.dataset.colorMode,'dark');
 assert.equal(p.requests.at(-1).body.preference,'dark');
});
test('preference synchronizes across pages and invalid values fall back to system',()=>{
 const p=page();p.storage('dark');assert.equal(p.root.dataset.colorMode,'dark');p.storage(null);assert.equal(p.root.dataset.themePreference,'system');assert.equal(p.root.dataset.colorMode,'light');
});

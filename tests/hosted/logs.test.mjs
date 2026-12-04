import assert from 'node:assert/strict';
import vm from 'node:vm';
import {build} from 'esbuild';

// Exercise the hosted adapter with authenticated HTTP responses, without a
// provider account. A broken log route must not hide scientific history.
const bundle=await build({entryPoints:['monitoring/hosted-entry.js'],bundle:true,write:false,format:'iife',plugins:[{
 name:'test-auth',setup(b){
  b.onResolve({filter:/^@supabase\/supabase-js$/},()=>({path:'auth',namespace:'test'}));
  b.onLoad({filter:/.*/,namespace:'test'},()=>({contents:`export const createClient=()=>({auth:{
   getSession:async()=>({data:{session:{user:{id:'viewer'},access_token:'test'}}}),onAuthStateChange:()=>{}
  },from:()=>({select:()=>({order:async()=>({data:[{id:'project',name:'Project'}]})})})});`}));
 }
}]});
let text='initializing\n',unavailable=false,missing=false;
const calls=[],elements=new Map();
class Element {
 children=[];dataset={};value='';textContent='';hidden=false;
 append(child){this.children.push(child)}
 replaceChildren(){this.children=[];this.textContent=''}
}
const window=new EventTarget();
window.MONITOR_CONFIG={supabaseUrl:'https://api.test',publishableKey:'public',projectId:'project'};
const context={URL,AbortSignal,Event,setTimeout,location:{origin:'https://dashboard.test'},
 window,
 document:{getElementById(id){if(!elements.has(id))elements.set(id,new Element());return elements.get(id)},createElement:()=>new Element()},
 fetch:async(url)=>{
  const path=url.pathname;calls.push(path);
  const log=path.endsWith('/log');
  const value=log?{available:!missing,text:missing?null:text,observed_at:'2026-12-01T11:00:00Z'}:
   path.endsWith('/epochs')?{items:[{epoch:1,action_mt5r:0.1}],next_cursor:null}:
   {run_id:'experiment',attempt_id:'attempt',history_revision:'attempt'};
  return {ok:!(log&&unavailable),status:log&&unavailable?503:200,json:async()=>value};
 }
};
vm.runInNewContext(bundle.outputFiles[0].text,context);
const source=context.window.monitorSource;
await source.ready;
const read=()=>source.request('/api/experiments/experiment');
assert.equal((await read()).log_tail,'initializing\n');
text='epoch 1\n<script>literal text</script>';
assert.equal((await read()).log_tail,text,'refresh must fetch the new log snapshot');
missing=true;
assert.match((await read()).log_message,/Waiting for the VSC uploader/);
unavailable=true;
const partial=await read();
assert.equal(partial.history[0].action_mt5r,0.1);
assert.match(partial.log_message,/Retrying/);
assert.equal(calls.filter(p=>p.endsWith('/attempts/attempt/log')).length,4);
console.log('Hosted log refresh, empty snapshots and failure isolation checks passed.');

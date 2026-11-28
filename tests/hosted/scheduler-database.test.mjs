import {PGlite} from '@electric-sql/pglite';
import {readFile,readdir} from 'node:fs/promises';
import assert from 'node:assert/strict';
const db=new PGlite();
try{
  await db.exec(`create role anon;create role authenticated;create role service_role bypassrls;
    create schema auth;create function auth.uid() returns uuid language sql stable as $$ select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid $$;
    grant usage on schema public,auth to anon,authenticated,service_role;grant execute on function auth.uid() to authenticated;`);
  const migrations=(await readdir('supabase/migrations')).filter(f=>f.endsWith('.sql')).sort();
  for(const name of migrations.filter(n=>n<'20261128'))await db.exec(await readFile('supabase/migrations/'+name,'utf8'));
  const id=n=>`10000000-0000-4000-8000-${String(n).padStart(12,'0')}`;
  const project=id(1),other=id(2),profile=id(3),secondProfile=id(4),owner=id(5),stranger=id(6),credential=id(7),trainingKey=id(8),experiment=id(9),attempt=id(10);
  await db.query(`insert into monitor_projects(id,name) values($1,'main'),($2,'other')`,[project,other]);
  await db.query(`insert into project_members values($1,$2,'owner'),($3,$4,'owner')`,[project,owner,other,stranger]);
  await db.query(`insert into source_profiles(project_id,id,label) values($1,$2,'main wice'),($1,$3,'second account')`,[project,profile,secondProfile]);
  await db.query(`insert into upload_credentials(id,project_id,profile_id,token_hash,label,scopes,expires_at) values
    ($1,$2,$3,'scheduler-hash','scheduler',array['scheduler:write'],now()+interval '1 day'),
    ($4,$2,$3,'training-hash','training',array['training:write'],now()+interval '1 day')`,[credential,project,profile,trainingKey]);
  await db.query(`insert into scheduler_observations values($1,$2,'old',now()-interval '1 day','{"state":"COMPLETED"}')`,[project,profile]);
  for(const name of migrations.filter(n=>n>='20261128'))await db.exec(await readFile('supabase/migrations/'+name,'utf8'));
  assert.equal((await db.query(`select cluster from scheduler_observations where job_id='old'`)).rows[0].cluster,'wice','existing observations survive migration');
  let sequence=0;
  const sources={squeue:{status:'ok',complete:true},sacct:{status:'ok',complete:true}};
  const snapshot=(jobs,stamp,options={})=>({event_id:crypto.randomUUID(),experiment_id:id(20),attempt_id:id(21),sequence:++sequence,kind:'scheduler_snapshot',observed_at:stamp,payload:{cluster:'wice',jobs,sources,...options}});
  const ingest=async(events,key=credential)=>{
    await db.query('update upload_credentials set rate_window=null where id=$1',[key]);
    return (await db.query('select monitor_ingest($1,$2::jsonb) as result',[key,JSON.stringify(events)])).rows[0].result;
  };
  const pending={job_id:'62942741',state:'PENDING',name:'sta2-test',partition:'gpu_a100',reason:'Priority',estimated_start_at:null,started_at:null};
  const stamp=n=>`2026-11-28T${String(n).padStart(2,'0')}:00:00Z`;
  // Use historical observations to exercise monotonic projection without future timestamps.
  const first=snapshot([pending],stamp(1));
  assert.equal((await ingest([first])).accepted.length,1);
  assert.equal((await ingest([first])).duplicates.length,1);
  await assert.rejects(()=>ingest([snapshot([pending],stamp(2))],trainingKey),/scope_denied/);
  await ingest([snapshot([{...pending,estimated_start_at:stamp(8)}],stamp(2))]);
  await ingest([snapshot([{...pending,estimated_start_at:stamp(9)}],stamp(3))]);
  await ingest([snapshot([{...pending,estimated_start_at:stamp(7)}],stamp(2))]);
  let row=(await db.query(`select payload from scheduler_observations where job_id='62942741'`)).rows[0].payload;
  assert.equal(row.estimated_start_at,stamp(9),'older deliveries cannot restore an old estimate');
  // A training upload joins the scheduler job rather than creating scheduler data.
  const training=(kind,payload,n)=>({event_id:crypto.randomUUID(),experiment_id:experiment,attempt_id:attempt,sequence:n,kind,observed_at:stamp(3),payload});
  await ingest([training('experiment_registered',{model:'sta2'},1),training('attempt_started',{job_id:pending.job_id,cluster:'wice'},2)],trainingKey);
  await ingest([snapshot([{...pending,state:'RUNNING',estimated_start_at:null,started_at:stamp(4)}],stamp(4))]);
  await db.exec(`set role authenticated;select set_config('request.jwt.claim.sub','${owner}',false)`);
  const run=(await db.query('select monitor_run($1,$2) as run',[project,experiment])).rows[0].run;
  assert.equal(run.profile_id,profile);assert.equal(run.cluster,'wice');
  assert.equal(run.scheduler.state,'RUNNING');assert.equal(run.scheduler.payload.started_at,stamp(4));
  const overview=(await db.query('select monitor_overview($1) as rows',[project])).rows[0].rows;
  assert.equal(overview[0].scheduler.payload.started_at,stamp(4),'overview includes time/reason payload');
  await db.exec('reset role');
  // Neither errors nor absence from an incomplete queue can turn a running job terminal.
  await ingest([snapshot([],stamp(5),{sources:{squeue:{status:'error',complete:false},sacct:{status:'ok',complete:true}}})]);
  assert.equal((await db.query(`select payload->>'state' as state from scheduler_observations where job_id=$1`,[pending.job_id])).rows[0].state,'RUNNING');
  await ingest([snapshot([],stamp(6),{sources:{squeue:{status:'ok',complete:true},sacct:{status:'error',complete:false}}})]);
  assert.equal((await db.query(`select payload->>'state' as state from scheduler_observations where job_id=$1`,[pending.job_id])).rows[0].state,'UNKNOWN');
  await ingest([snapshot([{...pending,state:'CANCELLED',estimated_start_at:null}],stamp(7))]);
  // Last chunk alone declares a complete snapshot; earlier chunks are not retired.
  const part=snapshot([{...pending,job_id:'42_1'}],stamp(8));delete part.payload.sources;
  await ingest([part,snapshot([{...pending,job_id:'42_2'}],stamp(8))]);
  assert.equal((await db.query(`select count(*)::int as n from scheduler_observations where payload->>'state'='PENDING'`)).rows[0].n,2);
  // Same job number in another cluster and another account remains independent.
  await ingest([snapshot([pending],stamp(9),{cluster:'other'})]);
  await db.query(`insert into scheduler_observations(project_id,profile_id,cluster,job_id,observed_at,payload) values($1,$2,'wice',$3,$4,$5)`,[project,secondProfile,pending.job_id,stamp(9),JSON.stringify(pending)]);
  assert.equal((await db.query(`select count(*)::int as n from scheduler_observations where job_id=$1`,[pending.job_id])).rows[0].n,3);
  await db.exec(`set role authenticated;select set_config('request.jwt.claim.sub','${owner}',false)`);
  let jobs=(await db.query('select monitor_jobs($1,2,0) as jobs',[project])).rows[0].jobs;
  assert.equal(jobs.length,2);assert.ok(jobs.every(j=>j.state==='PENDING'),'pending jobs sort ahead of history');
  const next=(await db.query('select monitor_jobs($1,2,2) as jobs',[project])).rows[0].jobs;
  assert.ok(next.every(j=>!jobs.some(previous=>previous.job_id===j.job_id&&previous.cluster===j.cluster&&previous.profile_id===j.profile_id)));
  assert.equal((await db.query('select monitor_scheduler_status($1) as sources',[project])).rows[0].sources.length,2);
  assert.equal((await db.query('select monitor_jobs($1) as jobs',[other])).rows[0].jobs.length,0);
  await assert.rejects(()=>db.query(`update scheduler_observations set payload='{}'`),/permission denied/);
  await db.exec(`select set_config('request.jwt.claim.sub','${stranger}',false)`);
  assert.equal((await db.query('select monitor_jobs($1) as jobs',[project])).rows[0].jobs.length,0);
  assert.equal((await db.query('select monitor_scheduler_status($1) as sources',[project])).rows[0].sources.length,0);
  await db.exec('reset role;set role anon');
  await assert.rejects(()=>db.query('select monitor_jobs($1)',[project]),/permission denied/);
  console.log('Scheduler migration, estimates, replay, partial sources, missing jobs, pagination and RLS checks passed.');
}finally{await db.close()}

// Shared by the local and hosted views. Job identities include their source.
window.monitorJobs = (() => {
  const reports={attempt_started:'TRAINING_REPORTED',attempt_submitted:'PENDING_REPORTED',training_finished:'FINISHED_REPORTED',training_failed:'FAILED_REPORTED',batch_exit_reported:'EXIT_REPORTED',submission_unknown:'SUBMISSION_UNKNOWN'};
  const key=r=>JSON.stringify([r.profile_id||'',r.cluster||'',String(r.job_id||'')]);
  const match=(r,jobs)=>jobs.find(j=>key(j)===key(r));
  // Overview/detail and queue are separate requests. An embedded observation
  // must not pin the row to an older state or estimate after the queue refreshes.
  const scheduler=(r,jobs)=>{
    const embedded=r.scheduler,queued=match(r,jobs);
    if(!embedded)return queued||null;
    if(!queued)return embedded;
    const embeddedTime=millis(embedded.observed_at),queueTime=millis(queued.observed_at);
    return Number.isFinite(embeddedTime)&&(!Number.isFinite(queueTime)||embeddedTime>queueTime)?embedded:queued;
  };
  const payload=s=>s?.payload||s||{};
  const state=(r,jobs)=>scheduler(r,jobs)?.state||reports[r.reported_state]||r.state||(r.job_id?'UNKNOWN':'UNLINKED');
  const millis=v=>typeof v==='number'?v*1000:Date.parse(v);
  const stale=s=>s?.observed_at&&Date.now()-millis(s.observed_at)>900000;
  const sourceState=s=>s.status==='ok'&&s.last_success&&Date.now()/1000-s.last_success>(s.stale_after||240)?'stale':s.status||'unavailable';
  const schedulerRecovery=meta=>Object.entries(meta).some(([key,s])=>(key==='scheduler'||key.startsWith('scheduler:'))&&(!s.last_success||Date.now()/1000-s.last_success>(s.stale_after||900)));
  const date=v=>v&&Number.isFinite(millis(v))?new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Brussels',day:'2-digit',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).format(new Date(millis(v))):'Not available yet';
  function rows(runs,jobs){
    const result=[...runs,...jobs.filter(j=>!runs.some(r=>key(r)===key(j))).map(j=>({...j,run_id:'job:'+key(j),model:j.name}))];
    const priority=r=>['PENDING','PENDING_REPORTED'].includes(state(r,jobs))?0:['RUNNING','TRAINING_REPORTED','CONFIGURING','COMPLETING'].includes(state(r,jobs))?1:2;
    return result.sort((a,b)=>priority(a)-priority(b));
  }
  function start(r,jobs){
    const observation=scheduler(r,jobs),s=payload(observation),pending=['PENDING','PENDING_REPORTED'].includes(state(r,jobs));
    return {value:pending?s.estimated_start_at:s.started_at,label:pending?(stale(observation)?'Last estimate · stale':'Estimated'):'Started'};
  }
  function counts(rows,jobs){
    const unique=[...new Map(rows.map(r=>[r.job_id?key(r):r.run_id,r])).values()];
    const groups={'Running / reported':['RUNNING','TRAINING_REPORTED','CONFIGURING','COMPLETING'],Pending:['PENDING','PENDING_REPORTED'],'Finished / reported':['COMPLETED','FINISHED_REPORTED'],'Failed / reported':['FAILED','FAILED_REPORTED','TIMEOUT','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','SUBMISSION_FAILED']};
    return Object.entries(groups).map(([label,states])=>[label,unique.filter(r=>states.includes(state(r,jobs))).length]);
  }
  return {key,match,scheduler,payload,state,stale,sourceState,schedulerRecovery,date,rows,start,counts,reports};
})();

-- Existing scheduler uploads in this deployment target wice. Future clusters
-- have separate identities, including jobs with the same numeric/array ID.
alter table public.scheduler_observations add column cluster text not null default 'wice';
alter table public.scheduler_observations drop constraint scheduler_observations_pkey;
alter table public.scheduler_observations add primary key(project_id,profile_id,cluster,job_id);

create table public.scheduler_collections (
  project_id uuid not null, profile_id uuid not null, cluster text not null,
  observed_at timestamptz not null, sources jsonb not null,
  last_queue_success timestamptz, last_accounting_success timestamptz,
  primary key(project_id,profile_id,cluster),
  foreign key(project_id,profile_id) references public.source_profiles(project_id,id)
);
alter table public.scheduler_collections enable row level security;
revoke all on public.scheduler_collections from anon,authenticated;
grant select on public.scheduler_collections to authenticated;
grant all on public.scheduler_collections to service_role;
create policy member_read on public.scheduler_collections for select to authenticated
  using(public.monitor_member(project_id));

create or replace function public.monitor_scheduler_ingest(p_project uuid,p_profile uuid,p_stamp timestamptz,p_body jsonb)
returns void language plpgsql security invoker set search_path=public as $$
declare job jsonb; target_cluster text := p_body->>'cluster';
begin
  if target_cluster is null or target_cluster !~ '^[A-Za-z0-9_-]{1,100}$' then raise exception 'invalid_scheduler'; end if;
  if exists(select 1 from scheduler_collections where project_id=p_project and profile_id=p_profile
      and cluster=target_cluster and observed_at>p_stamp) then return; end if;
  for job in select value from jsonb_array_elements(p_body->'jobs') loop
    insert into scheduler_observations(project_id,profile_id,cluster,job_id,observed_at,payload)
      values(p_project,p_profile,target_cluster,job->>'job_id',p_stamp,job || jsonb_build_object('cluster',target_cluster))
    on conflict(project_id,profile_id,cluster,job_id) do update
      set observed_at=excluded.observed_at,payload=excluded.payload
      where scheduler_observations.observed_at<=excluded.observed_at;
  end loop;
  -- Only the last chunk carries sources. A missing job is never proof of success.
  if p_body#>>'{sources,squeue,complete}'='true' then
    update scheduler_observations set observed_at=p_stamp,
      payload=payload || jsonb_build_object('state','UNKNOWN','estimated_start_at',null,
        'reason','Left queue; awaiting accounting confirmation')
      where project_id=p_project and profile_id=p_profile and cluster=target_cluster and observed_at<p_stamp
        and payload->>'state' in ('PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED');
  end if;
  if p_body ? 'sources' then
    insert into scheduler_collections values(p_project,p_profile,target_cluster,p_stamp,p_body->'sources',
      case when p_body#>>'{sources,squeue,complete}'='true' then p_stamp end,
      case when p_body#>>'{sources,sacct,complete}'='true' then p_stamp end)
    on conflict(project_id,profile_id,cluster) do update set observed_at=excluded.observed_at,sources=excluded.sources,
      last_queue_success=coalesce(excluded.last_queue_success,scheduler_collections.last_queue_success),
      last_accounting_success=coalesce(excluded.last_accounting_success,scheduler_collections.last_accounting_success)
      where scheduler_collections.observed_at<=excluded.observed_at;
  end if;
end $$;
revoke all on function public.monitor_scheduler_ingest(uuid,uuid,timestamptz,jsonb) from public,anon,authenticated;
grant execute on function public.monitor_scheduler_ingest(uuid,uuid,timestamptz,jsonb) to service_role;

create or replace function public.monitor_jobs(p_project uuid,p_limit integer default 50,p_offset integer default 0)
returns jsonb language sql stable security invoker set search_path=public as $$
  select coalesce(jsonb_agg(item order by priority,observed_at desc,profile_id,cluster,job_id),'[]') from (
    select o.payload || jsonb_build_object('job_id',o.job_id,'profile_id',o.profile_id,'cluster',o.cluster,'observed_at',o.observed_at) as item,
      case o.payload->>'state' when 'PENDING' then 0 when 'RUNNING' then 1 when 'CONFIGURING' then 1
        when 'COMPLETING' then 1 else 2 end as priority,o.observed_at,o.profile_id,o.cluster,o.job_id
    from scheduler_observations o where o.project_id=p_project
    order by priority,o.observed_at desc,o.profile_id,o.cluster,o.job_id
    limit least(200,greatest(1,p_limit)) offset greatest(0,p_offset)
  ) jobs;
$$;
revoke all on function public.monitor_jobs(uuid,integer,integer) from public,anon;
grant execute on function public.monitor_jobs(uuid,integer,integer) to authenticated;

create or replace function public.monitor_scheduler_status(p_project uuid)
returns jsonb language sql stable security invoker set search_path=public as $$
  select coalesce(jsonb_agg(jsonb_build_object('profile_id',s.profile_id,'label',p.label,'cluster',s.cluster,
    'observed_at',s.observed_at,'sources',s.sources,'last_queue_success',s.last_queue_success,
    'last_accounting_success',s.last_accounting_success) order by s.profile_id,s.cluster),'[]')
  from scheduler_collections s join source_profiles p on p.project_id=s.project_id and p.id=s.profile_id
  where s.project_id=p_project;
$$;
revoke all on function public.monitor_scheduler_status(uuid) from public,anon;
grant execute on function public.monitor_scheduler_status(uuid) to authenticated;

-- Preserve event receipts, training projections and credential scope checks.
create or replace function public.monitor_ingest(p_credential uuid, p_events jsonb)
returns jsonb language plpgsql security definer set search_path = public as $$
declare
  cred upload_credentials%rowtype; ev jsonb; body jsonb; event_uuid uuid; experiment_uuid uuid;
  attempt_uuid uuid; parent_uuid uuid; seq bigint; kind text; stamp timestamptz;
  hashed text; previous_hash text; accepted jsonb := '[]'; duplicates jsonb := '[]';
  exp experiments%rowtype; att attempts%rowtype; existing_metrics jsonb; job jsonb;
begin
  select * into cred from upload_credentials where id=p_credential for update;
  if not found or cred.revoked_at is not null or cred.expires_at<=now() then
    raise exception 'credential_denied' using errcode='42501';
  end if;
  if jsonb_typeof(p_events)<>'array' or jsonb_array_length(p_events) not between 1 and 50
      or octet_length(p_events::text)>262144 then raise exception 'invalid_batch'; end if;
  if cred.rate_window is not null and cred.rate_window>now()-interval '1 minute' and cred.rate_count>=10 then
    raise exception 'rate_limited';
  end if;
  update upload_credentials set
    rate_count=case when rate_window>now()-interval '1 minute' then rate_count+1 else 1 end,
    rate_window=case when rate_window>now()-interval '1 minute' then rate_window else now() end,
    last_used_at=now() where id=cred.id;
  -- Serialize projection changes for a small project, independent of Edge worker lifetime.
  perform 1 from monitor_projects where id=cred.project_id for update;
  for ev in select value from jsonb_array_elements(p_events) loop
    event_uuid := (ev->>'event_id')::uuid; experiment_uuid := (ev->>'experiment_id')::uuid;
    attempt_uuid := (ev->>'attempt_id')::uuid; seq := (ev->>'sequence')::bigint;
    kind := ev->>'kind'; body := ev->'payload'; stamp := (ev->>'observed_at')::timestamptz;
    if seq<=0 or seq>=9007199254740992 or stamp>now()+interval '10 minutes' or jsonb_typeof(body)<>'object' then
      raise exception 'invalid_event';
    end if;
    if (kind='scheduler_snapshot' and not 'scheduler:write'=any(cred.scopes)) or
       (kind<>'scheduler_snapshot' and not 'training:write'=any(cred.scopes)) then
      raise exception 'scope_denied' using errcode='42501';
    end if;
    hashed := encode(sha256(convert_to(ev::text,'UTF8')),'hex');
    select content_hash into previous_hash from ingest_receipts where project_id=cred.project_id and event_id=event_uuid;
    if found then
      if previous_hash<>hashed then raise exception 'event_conflict'; end if;
      duplicates := duplicates || jsonb_build_array(event_uuid); continue;
    end if;
    if exists(select 1 from ingest_receipts where project_id=cred.project_id and attempt_id=attempt_uuid and sequence=seq) then
      raise exception 'sequence_conflict';
    end if;
    if kind='scheduler_snapshot' then
      perform monitor_scheduler_ingest(cred.project_id,cred.profile_id,stamp,body);
    else
      select * into exp from experiments where project_id=cred.project_id and id=experiment_uuid;
      if kind='experiment_registered' then
        if found and (exp.profile_id<>cred.profile_id or exp.model<>body->>'model') then raise exception 'identity_conflict'; end if;
        insert into experiments(project_id,id,profile_id,model,configuration,comparison_identity)
          values(cred.project_id,experiment_uuid,cred.profile_id,body->>'model',coalesce(body->'configuration','{}'),body->'comparison_identity')
          on conflict(project_id,id) do update set
            configuration=case when experiments.configuration='{}' then excluded.configuration else experiments.configuration end,
            comparison_identity=coalesce(experiments.comparison_identity,excluded.comparison_identity);
      elsif not found or exp.profile_id<>cred.profile_id then raise exception 'experiment_not_registered'; end if;
      select * into att from attempts where project_id=cred.project_id and id=attempt_uuid;
      if not found then
        insert into attempts(project_id,id,experiment_id) values(cred.project_id,attempt_uuid,experiment_uuid);
      elsif att.experiment_id<>experiment_uuid then raise exception 'attempt_identity_conflict'; end if;
      if kind in ('attempt_started','attempt_submitted') then
        if att.job_id is not null and body->>'job_id' is not null and att.job_id<>body->>'job_id' then raise exception 'job_identity_conflict'; end if;
        update attempts set job_id=coalesce(job_id,body->>'job_id'),cluster=coalesce(cluster,body->>'cluster'),
          started_at=case when kind='attempt_started' then coalesce(started_at,stamp) else started_at end
          where project_id=cred.project_id and id=attempt_uuid;
        update experiments set current_attempt=attempt_uuid where project_id=cred.project_id and id=experiment_uuid and current_attempt is null;
      elsif kind='resume_confirmed' then
        parent_uuid := (body->>'parent_attempt_id')::uuid;
        if parent_uuid=attempt_uuid or not exists(select 1 from attempts where project_id=cred.project_id and id=parent_uuid and experiment_id=experiment_uuid) then
          raise exception 'parent_not_registered';
        end if;
        if exists(with recursive ancestors as (
          select id,parent_attempt_id,0 as depth from attempts where project_id=cred.project_id and id=parent_uuid
          union all select a.id,a.parent_attempt_id,p.depth+1 from ancestors p join attempts a
            on a.project_id=cred.project_id and a.id=p.parent_attempt_id where p.depth<100
        ) select 1 from ancestors where id=attempt_uuid) then raise exception 'branch_conflict'; end if;
        -- Parent must be current or an idempotent declaration on this branch. Prevent late branch activation.
        select * into exp from experiments where project_id=cred.project_id and id=experiment_uuid;
        if exp.current_attempt not in (parent_uuid,attempt_uuid) then raise exception 'branch_conflict'; end if;
        if att.parent_attempt_id is not null and (att.parent_attempt_id<>parent_uuid or att.resume_cutoff<>(body->>'cutoff')::int) then raise exception 'resume_conflict'; end if;
        update attempts set parent_attempt_id=parent_uuid,resume_cutoff=(body->>'cutoff')::int where project_id=cred.project_id and id=attempt_uuid;
        update experiments set current_attempt=attempt_uuid where project_id=cred.project_id and id=experiment_uuid;
      elsif kind='epoch_committed' then
        if (body->>'history_revision')::uuid<>attempt_uuid or (body->>'epoch')::int<1 then raise exception 'invalid_epoch'; end if;
        select metrics into existing_metrics from epoch_records where project_id=cred.project_id and attempt_id=attempt_uuid and epoch=(body->>'epoch')::int;
        if found and existing_metrics<>body then raise exception 'epoch_conflict'; end if;
        insert into epoch_records values(cred.project_id,attempt_uuid,(body->>'epoch')::int,body,stamp) on conflict do nothing;
      elsif kind='heartbeat' then
        insert into telemetry_samples values(cred.project_id,attempt_uuid,seq,stamp,body);
      elsif kind not in ('experiment_registered','progress','submission_unknown','training_finished','training_failed','batch_exit_reported') then
        raise exception 'unknown_kind';
      end if;
      -- Older observations are retained but cannot regress lifecycle or resource projections.
      update attempts set received_at=now(), last_measured_at=stamp,last_sequence=seq,
        producer_state=case when kind in ('attempt_started','attempt_submitted','submission_unknown','training_finished','training_failed','batch_exit_reported') then kind else producer_state end,
        telemetry=case when kind in ('heartbeat','progress') then telemetry || body else telemetry end,
        telemetry_at=case when kind in ('heartbeat','progress') then stamp else telemetry_at end,
        completion_reason=case when kind='training_finished' then body->>'completion_reason' else completion_reason end,
        batch_exit_code=case when kind='batch_exit_reported' then (body->>'exit_code')::int else batch_exit_code end
        where project_id=cred.project_id and id=attempt_uuid and last_sequence<seq;
    end if;
    insert into ingest_receipts(project_id,event_id,attempt_id,sequence,content_hash) values(cred.project_id,event_uuid,attempt_uuid,seq,hashed);
    accepted := accepted || jsonb_build_array(event_uuid);
  end loop;
  return jsonb_build_object('accepted',accepted,'duplicates',duplicates);
end $$;
revoke all on function public.monitor_ingest(uuid,jsonb) from public,anon,authenticated;
grant execute on function public.monitor_ingest(uuid,jsonb) to service_role;


create or replace function public.monitor_run(p_project uuid,p_experiment uuid)
returns jsonb language sql stable security invoker set search_path=public as $$
 select jsonb_build_object(
  'run_id',e.id,'model',e.model,'config',e.configuration || jsonb_build_object('comparison_identity',e.comparison_identity),
  'attempt_id',a.id,'profile_id',e.profile_id,'cluster',coalesce(a.cluster,'wice'),'job_id',a.job_id,'reported_state',a.producer_state,
  'last_measurement',a.last_measured_at,'last_upload',a.received_at,
  'history_revision',e.current_attempt,'metric_source','api',
  'submitted',extract(epoch from e.created_at),
  'telemetry',coalesce(a.telemetry,'{}') || jsonb_build_object('heartbeat',extract(epoch from a.telemetry_at),'completion_reason',a.completion_reason),
  'attempts',coalesce((select jsonb_agg(jsonb_build_object('attempt_id',t.id,'job_id',t.job_id,
    'parent_attempt_id',t.parent_attempt_id,'resumed_from_epoch',t.resume_cutoff,'reported_state',t.producer_state,
    'last_measurement',t.last_measured_at,'last_upload',t.received_at,'batch_exit_code',t.batch_exit_code) order by t.started_at nulls first,t.received_at)
    from attempts t where t.project_id=e.project_id and t.experiment_id=e.id),'[]'),
  'history',coalesce((select jsonb_agg(h.metrics order by h.epoch) from
    (select * from monitor_history(e.project_id,e.id) limit 200) h),'[]'),
  'samples',coalesce((select jsonb_agg(s.payload || jsonb_build_object('heartbeat',extract(epoch from s.observed_at)) order by s.observed_at)
    from (select * from telemetry_samples where project_id=e.project_id and attempt_id=a.id order by observed_at desc limit 300) s),'[]'),
  'scheduler', (select jsonb_build_object('state',o.payload->>'state','observed_at',o.observed_at,'payload',o.payload)
    from scheduler_observations o where o.project_id=e.project_id and o.profile_id=e.profile_id and o.cluster=coalesce(a.cluster,'wice') and o.job_id=a.job_id)
 ) from experiments e left join attempts a on a.project_id=e.project_id and a.id=e.current_attempt
   where e.project_id=p_project and e.id=p_experiment;
$$;
revoke all on function public.monitor_run(uuid,uuid) from public;
grant execute on function public.monitor_run(uuid,uuid) to authenticated;

create or replace function public.monitor_overview(p_project uuid,p_limit integer default 50,p_offset integer default 0)
returns jsonb language sql stable security invoker set search_path=public as $$
 select coalesce(jsonb_agg(row order by created_at desc),'[]') from (
   select e.created_at, jsonb_build_object('run_id',e.id,'model',e.model,'attempt_id',a.id,'profile_id',e.profile_id,'cluster',coalesce(a.cluster,'wice'),'job_id',a.job_id,
     'reported_state',a.producer_state,'last_measurement',a.last_measured_at,'last_upload',a.received_at,
     'latest',(select metrics from monitor_history(e.project_id,e.id) order by epoch desc limit 1),
     'best',(select metrics from monitor_history(e.project_id,e.id) where metrics->>'action_mt5r' is not null order by (metrics->>'action_mt5r')::double precision desc,epoch limit 1),
     'scheduler',(select jsonb_build_object('state',o.payload->>'state','observed_at',o.observed_at,'payload',o.payload) from scheduler_observations o
       where o.project_id=e.project_id and o.profile_id=e.profile_id and o.cluster=coalesce(a.cluster,'wice') and o.job_id=a.job_id)) as row
   from experiments e left join attempts a on a.project_id=e.project_id and a.id=e.current_attempt
   where e.project_id=p_project order by e.created_at desc limit least(200,greatest(1,p_limit)) offset greatest(0,p_offset)
 ) limited;
$$;
revoke all on function public.monitor_overview(uuid,integer,integer) from public;
grant execute on function public.monitor_overview(uuid,integer,integer) to authenticated;

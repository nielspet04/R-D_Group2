-- Keep one bounded latest log per attempt; existing attempt RLS applies.
alter table public.attempts
  add column log_tail text check(octet_length(log_tail)<=16000),
  add column log_observed_at timestamptz,
  add column log_sequence bigint not null default 0;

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
      elsif kind='log_tail' then
        if jsonb_typeof(body->'text') is distinct from 'string' or octet_length(body->>'text')>16000 then
          raise exception 'invalid_log';
        end if;
        update attempts set log_tail=body->>'text',log_observed_at=stamp,log_sequence=seq
          where project_id=cred.project_id and id=attempt_uuid and log_sequence<seq;
      elsif kind='heartbeat' then
        insert into telemetry_samples values(cred.project_id,attempt_uuid,seq,stamp,body);
      elsif kind not in ('experiment_registered','progress','submission_unknown','training_finished','training_failed','batch_exit_reported') then
        raise exception 'unknown_kind';
      end if;
      -- Older observations are retained but cannot regress lifecycle or resource projections.
      if kind<>'log_tail' then
      update attempts set received_at=now(), last_measured_at=stamp,last_sequence=seq,
        producer_state=case when kind in ('attempt_started','attempt_submitted','submission_unknown','training_finished','training_failed','batch_exit_reported') then kind else producer_state end,
        telemetry=case when kind in ('heartbeat','progress') then telemetry || body else telemetry end,
        telemetry_at=case when kind in ('heartbeat','progress') then stamp else telemetry_at end,
        completion_reason=case when kind='training_finished' then body->>'completion_reason' else completion_reason end,
        batch_exit_code=case when kind='batch_exit_reported' then (body->>'exit_code')::int else batch_exit_code end
        where project_id=cred.project_id and id=attempt_uuid and last_sequence<seq;
      end if;
    end if;
    insert into ingest_receipts(project_id,event_id,attempt_id,sequence,content_hash) values(cred.project_id,event_uuid,attempt_uuid,seq,hashed);
    accepted := accepted || jsonb_build_array(event_uuid);
  end loop;
  return jsonb_build_object('accepted',accepted,'duplicates',duplicates);
end $$;
revoke all on function public.monitor_ingest(uuid,jsonb) from public,anon,authenticated;
grant execute on function public.monitor_ingest(uuid,jsonb) to service_role;

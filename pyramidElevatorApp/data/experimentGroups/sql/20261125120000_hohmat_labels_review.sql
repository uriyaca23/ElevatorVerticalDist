-- Web-app tables for the Hohmat experiment: same shape as shaft_labels and
-- shaft_session_review, but keyed to public.hohmat_sessions so the two
-- datasets never mix.
create table if not exists public.hohmat_labels (
  id            bigserial primary key,
  session_id    bigint not null references public.hohmat_sessions(id) on delete cascade,
  start_ms      bigint not null,
  end_ms        bigint not null,
  type          text   not null check (type in ('up', 'down')),
  height_diff_m double precision,
  description   text,
  labeled_by    text,
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now(),
  check (end_ms > start_ms)
);

create index if not exists hohmat_labels_session_id_idx on public.hohmat_labels (session_id);

-- No anon/authenticated policies: only the web app's server (service_role) reads or writes.
alter table public.hohmat_labels enable row level security;

create table if not exists public.hohmat_session_review (
  session_id  bigint primary key references public.hohmat_sessions(id) on delete cascade,
  approved_at timestamptz,
  approved_by text,
  deleted_at  timestamptz,
  deleted_by  text,
  updated_at  timestamptz not null default now()
);

alter table public.hohmat_session_review enable row level security;

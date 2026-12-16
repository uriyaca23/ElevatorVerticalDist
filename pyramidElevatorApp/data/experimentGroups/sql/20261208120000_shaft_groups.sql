-- Experiment groups ("walks"): most Shaft experiments were recorded on 3–4
-- phones at once, so one walk is several rows of shaft_sessions. The research
-- repo (pyramidElevatorApp/data/experimentGroups) groups them and works out,
-- per walk, where it was, the temperature, the building and its plan, the
-- plan's floors and the GT (the GT itself is in shaft_labels, one copy per
-- recording on that phone's clock). Its `push` step writes these tables; the
-- web app only reads them. Each table keeps a few columns to query by and the
-- research repo's whole record in `data`.

-- A building an experiment walk was done in.
create table if not exists public.shaft_buildings (
  id          text primary key,              -- e.g. beersheva-lamdan-15
  name        text,
  address     text,
  city        text,
  block       text,                          -- גוש
  parcel      text,                          -- חלקה
  lat         double precision,
  lon         double precision,
  plan_status text,                          -- done / manual / …
  data        jsonb not null default '{}'::jsonb,
  updated_at  timestamptz not null default now()
);

-- A building's plan (gramushka) PDF in the Firebase bucket, and the floors read off it.
create table if not exists public.shaft_plans (
  path        text primary key,              -- web-assets/gramushka/buildings/<file>.pdf
  building_id text not null references public.shaft_buildings(id) on delete cascade,
  used        boolean not null default false, -- the plan whose floors the GT used
  floors      jsonb,                         -- [{name, elevation_m, page, note}], lowest first; null: not read
  extraction  jsonb,                         -- the whole extraction (method, who, when)
  updated_at  timestamptz not null default now()
);

create index if not exists shaft_plans_building_id_idx on public.shaft_plans (building_id);

-- One walk.
create table if not exists public.shaft_groups (
  id                  text primary key,      -- g<local YYYYMMDD-HHMM>-<lowest session id>
  start_ms            bigint not null,
  end_ms              bigint not null,
  legacy              boolean not null default false, -- the old lab experiments (legacy_import)
  flags               text[] not null default '{}',
  lat                 double precision,
  lon                 double precision,
  position_source     text,                  -- gps_entry / gps_median / neighbours / metadata / …
  started_outdoors    boolean,
  site                text,
  building_id         text references public.shaft_buildings(id) on delete set null,
  plan_path           text references public.shaft_plans(path) on delete set null,
  temperature_c       double precision,      -- the one the GT used
  weather_c           double precision,      -- Open-Meteo at the walk's place and time
  temperature_source  text,
  start_floor         text,
  start_floor_source  text,
  gt_status           text,                  -- done / flagged / failed / pending
  ride_count          integer not null default 0, -- rides in its GT
  gt                  jsonb,                 -- the GT summary: rides (floors, heights, phones), offsets, notes, dropped
  data                jsonb not null default '{}'::jsonb,
  updated_at          timestamptz not null default now()
);

create index if not exists shaft_groups_building_id_idx on public.shaft_groups (building_id);

-- Which walk each recording belongs to.
create table if not exists public.shaft_group_members (
  session_id      bigint primary key references public.shaft_sessions(id) on delete cascade,
  group_id        text not null references public.shaft_groups(id) on delete cascade,
  device_id       text,
  clock_offset_ms integer,                   -- its clock minus the walk's reference phone's
  is_reference    boolean not null default false,
  duplicate_of    bigint,                    -- the same recording uploaded as another row (files split)
  updated_at      timestamptz not null default now()
);

create index if not exists shaft_group_members_group_id_idx on public.shaft_group_members (group_id);

-- No anon/authenticated policies: only the web app's server and the research
-- repo (service_role) read or write.
alter table public.shaft_buildings enable row level security;
alter table public.shaft_plans enable row level security;
alter table public.shaft_groups enable row level security;
alter table public.shaft_group_members enable row level security;

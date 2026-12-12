# Shaft Lab (web_data_collection)

Next.js app for experimenters to browse Skydex shaft recordings, view the
barometer / accelerometer / gyroscope traces with the barometer-predicted
elevator rides, attach the building's garamushka PDF, and label the true
ride intervals.

- Two experiments, kept apart: **Shaft** and **Hohmat** (Android app
  `org.ds.skydex.hohmat`, same data format). Each login is bound to one
  experiment (`lib/auth.ts`: `shaftAdmin` → Shaft, `ronel` → Hohmat), and its
  bucket + tables come from one config object in `lib/experiments.ts`. The
  Shaft bullets below have Hohmat twins: `hohmat_sessions`, `hohmat_labels`,
  `hohmat_session_review`, bucket `nahori-hohmat`.
- Sessions: Supabase `public.shaft_sessions` (written by the Skydex app, branch `shaftApp`).
- Sensor CSVs: Firebase Storage bucket `nahori-shaft`, read server-side with the admin SDK.
- Labels: Supabase `public.shaft_labels` (`supabase/migrations/`).
- Garamushka PDFs: `nahori-shaft/web-assets/gramushka/<session_id>.pdf`.
- Walks (one walk recorded on several phones at once): Supabase `shaft_groups`,
  `shaft_group_members`, `shaft_buildings`, `shaft_plans`, written by the research
  repo's experiment-groups push (read in `lib/groups.ts`, grouped in `lib/walks.ts`).
  The experiments list shows them as a tree and an experiment page shows its walk.
  The Garamushka viewer falls back to the walk's building plan (collapsed until
  opened) after the session's own PDF and the legacy shared plan; the walk card
  names the PDF the floors come from and links to it
  (`/api/sessions/<id>/gramushka?plan=walk`). Shaft only.
- Predicted rides: `lib/barometer.ts`, a port of the Python pressure-filter
  segmenter, kept in parity by `tests/barometer.test.ts`.
- GPS map + stay / movement: `lib/gpsStay.ts`, a port of the sibling repo
  `gps_stay`'s `ProbabilisticStayDetector`, kept in parity by
  `tests/gpsStay.test.ts`; fixes come from the session's `loc` file (`lib/gnss.ts`).
- NMEA changepoints: per-second mean C/N0 from the `nmea` file (`lib/gnss.ts`,
  matches nahori's `parse_nmea_txt`), segmented by PELT (`lib/changepoint.ts`).

## Setup

```bash
cd web_data_collection
npm install
cp .env.example .env.local   # fill in the keys
npm run dev                  # http://localhost:3000
```

Apply the files in `supabase/migrations/` once in the Supabase SQL editor
before saving labels (`20261125120000_hohmat_labels_review.sql` adds the
Hohmat tables).

## Tests

```bash
npm test
# after changing the Python or TS segmenter, regenerate the parity fixture:
uv run python scripts/make_baro_fixture.py
# after changing gps_stay or lib/gpsStay.ts (needs ../../gps_stay, optionally ../../nahori):
uv run python scripts/make_gps_stay_fixture.py
```

## Deploy (Vercel)

Import the repo, set **Root Directory** to `web_data_collection`, and add the variables from
`.env.example` to the project's environment.

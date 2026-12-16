# The `shaft_*` tables

The SQL that created the Supabase tables this package's `push` and
`dbFetchingExperiment` write: `shaft_labels`, `shaft_session_review`,
`shaft_groups`, `shaft_group_members`, `shaft_buildings` and `shaft_plans`.
The Hohmat tables in `20261125120000_hohmat_labels_review.sql` were never
created. The files were applied by hand in the SQL editor, so they are not in
any migration history.

They came from Shaft Lab's `web_data_collection/supabase/migrations/`. Shaft
Lab has moved to the Skydex repo as **Kepler Data Collection**
(`keplerDataCollection/`). Since 2026-12-16 it reads its own copies of these
tables: `walks`, `walk_sessions`, `buildings`, `building_plans`,
`session_labels` and `session_review`, keyed to `recording_sessions`. Rows
written here after that date do not reach the website.

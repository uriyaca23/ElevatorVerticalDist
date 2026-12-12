import { notFound } from "next/navigation";
import { Suspense } from "react";
import { AppHeader } from "@/components/AppHeader";
import { DeleteExperimentButton } from "@/components/DeleteExperimentButton";
import { ExperimentWorkspace } from "@/components/ExperimentWorkspace";
import { GramushkaViewer } from "@/components/GramushkaViewer";
import { MetadataSummary } from "@/components/MetadataSummary";
import { NoiseSection } from "@/components/NoiseSection";
import { WalkSection } from "@/components/WalkSection";
import { currentExperiment } from "@/lib/currentExperiment";
import { findGramushka } from "@/lib/gramushka";
import { getWalkOfSession } from "@/lib/groups";
import type { SessionRow } from "@/lib/types";
import { getSession, sessionNoise } from "@/lib/sessions";

export default function ExperimentPage({ params }: PageProps<"/experiments/[id]">) {
  return (
    <Suspense
      fallback={
        <>
          <AppHeader>Experiments</AppHeader>
          <p className="p-6 text-sm text-neutral-500">Loading experiment…</p>
        </>
      }
    >
      <Experiment params={params} />
    </Suspense>
  );
}

async function Experiment({ params }: { params: PageProps<"/experiments/[id]">["params"] }) {
  const id = Number((await params).id);
  if (!Number.isInteger(id)) notFound();
  const session = await getSession(await currentExperiment(), id);
  if (!session) notFound();
  const timeZone = session.recording_settings?.timezone ?? "Asia/Jerusalem";
  return (
    <>
      <AppHeader>
        Experiments / #{session.id} · {session.username} · {session.session_tag}
      </AppHeader>
      <main className="mx-auto w-full max-w-[1600px] flex-1 space-y-4 p-4 sm:p-6">
        <MetadataSummary
          session={session}
          actions={
            <DeleteExperimentButton
              sessionId={session.id}
              name={session.recording_settings?.exp_name ?? `${session.username} · ${session.session_tag}`}
            />
          }
        />
        <Suspense fallback={null}>
          <Noise session={session} timeZone={timeZone} />
        </Suspense>
        <Suspense fallback={null}>
          <Walk sessionId={session.id} sharedPlan={session.recording_settings?.gramushka_path ?? null} timeZone={timeZone} />
        </Suspense>
        <GramushkaViewer sessionId={session.id} />
        <ExperimentWorkspace sessionId={session.id} timeZone={timeZone} />
      </main>
    </>
  );
}

// The walk this recording was part of; nothing when it is in none (or the
// walk tables are not there yet). Also works out which PDF the Garamushka
// viewer shows (same lookup as its route), so the card can say whether that
// is the plan the floors come from.
async function Walk({ sessionId, sharedPlan, timeZone }: { sessionId: number; sharedPlan: string | null; timeZone: string }) {
  const experiment = await currentExperiment();
  const result = await getWalkOfSession(experiment, sessionId).then(
    async (walk) => {
      const walkPlan = walk?.group.plan_path;
      const viewerPdf = walkPlan
        ? await findGramushka(experiment, sessionId, { shared: sharedPlan, walk: walkPlan }).then(
            (found) => found?.path ?? null,
            () => undefined, // bucket unreadable: unknown, the card links to the plan
          )
        : undefined;
      return { walk, viewerPdf };
    },
    (e: unknown) => ({ error: e instanceof Error ? e.message : String(e) }),
  );
  if ("error" in result) return <p className="text-sm text-red-600">Could not load the walk: {result.error}</p>;
  if (!result.walk) return null;
  return <WalkSection walk={result.walk} sessionId={sessionId} timeZone={timeZone} viewerPdf={result.viewerPdf} />;
}

// Whether the recording is noisy, from the app's GT file; nothing when it has no GT file.
async function Noise({ session, timeZone }: { session: SessionRow; timeZone: string }) {
  const noise = await sessionNoise(await currentExperiment(), session);
  return noise ? <NoiseSection noise={noise} timeZone={timeZone} /> : null;
}

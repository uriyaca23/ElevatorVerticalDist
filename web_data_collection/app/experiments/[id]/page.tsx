import { notFound } from "next/navigation";
import { Suspense } from "react";
import { AppHeader } from "@/components/AppHeader";
import { DeleteExperimentButton } from "@/components/DeleteExperimentButton";
import { ExperimentWorkspace } from "@/components/ExperimentWorkspace";
import { GramushkaViewer } from "@/components/GramushkaViewer";
import { GroupSiblings } from "@/components/GroupSiblings";
import { MetadataSummary } from "@/components/MetadataSummary";
import { NoiseSection } from "@/components/NoiseSection";
import { currentExperiment } from "@/lib/currentExperiment";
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
  const experiment = await currentExperiment();
  const session = await getSession(experiment, id);
  if (!session) notFound();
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
          <Noise session={session} timeZone={session.recording_settings?.timezone ?? "Asia/Jerusalem"} />
        </Suspense>
        <Suspense fallback={null}>
          <GroupSiblings experiment={experiment} sessionId={session.id} />
        </Suspense>
        <GramushkaViewer sessionId={session.id} />
        <ExperimentWorkspace sessionId={session.id} timeZone={session.recording_settings?.timezone ?? "Asia/Jerusalem"} />
      </main>
    </>
  );
}

// Whether the recording is noisy, from the app's GT file; nothing when it has no GT file.
async function Noise({ session, timeZone }: { session: SessionRow; timeZone: string }) {
  const noise = await sessionNoise(await currentExperiment(), session);
  return noise ? <NoiseSection noise={noise} timeZone={timeZone} /> : null;
}

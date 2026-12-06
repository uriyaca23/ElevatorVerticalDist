import { NextResponse } from "next/server";
import { currentExperiment } from "@/lib/currentExperiment";
import { gramushkaUploadUrl, gramushkaUrl } from "@/lib/gramushka";
import { getSession } from "@/lib/sessions";

export async function GET(_req: Request, ctx: RouteContext<"/api/sessions/[id]/gramushka">) {
  const id = Number((await ctx.params).id);
  const experiment = await currentExperiment();
  try {
    const session = await getSession(experiment, id);
    if (!session) return NextResponse.json({ error: "session not found" }, { status: 404 });
    const url = await gramushkaUrl(experiment, id, session.recording_settings?.gramushka_path);
    return NextResponse.json({ url, uploadUrl: gramushkaUploadUrl(experiment, id) });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 502 });
  }
}

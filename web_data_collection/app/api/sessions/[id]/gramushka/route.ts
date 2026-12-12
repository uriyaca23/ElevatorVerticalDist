import { NextResponse, type NextRequest } from "next/server";
import { currentExperiment } from "@/lib/currentExperiment";
import { gramushkaUploadUrl, gramushkaUrl, signedPdfUrl } from "@/lib/gramushka";
import { walkPlanPath } from "@/lib/groups";
import { getSession } from "@/lib/sessions";

/**
 * GET: the session's PDF for the viewer, as JSON (`{ url, source, uploadUrl }`).
 * GET ?plan=walk: a redirect to the session's walk's building plan (the one its
 * floors were read from), whatever the viewer shows; 404 when there is none.
 */
export async function GET(req: NextRequest, ctx: RouteContext<"/api/sessions/[id]/gramushka">) {
  const id = Number((await ctx.params).id);
  const experiment = await currentExperiment();
  try {
    const [session, walkPlan] = await Promise.all([getSession(experiment, id), walkPlanPath(experiment, id)]);
    if (!session) return NextResponse.json({ error: "session not found" }, { status: 404 });
    if (req.nextUrl.searchParams.get("plan") === "walk") {
      const url = walkPlan ? await signedPdfUrl(experiment, walkPlan) : null;
      if (!url) return NextResponse.json({ error: "the session's walk has no plan PDF" }, { status: 404 });
      return NextResponse.redirect(url, 307);
    }
    const found = await gramushkaUrl(experiment, id, {
      shared: session.recording_settings?.gramushka_path,
      walk: walkPlan,
    });
    return NextResponse.json({
      url: found?.url ?? null,
      source: found?.source ?? null,
      uploadUrl: gramushkaUploadUrl(experiment, id),
    });
  } catch (e) {
    return NextResponse.json({ error: e instanceof Error ? e.message : String(e) }, { status: 502 });
  }
}

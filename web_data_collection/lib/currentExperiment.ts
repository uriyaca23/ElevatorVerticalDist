import "server-only";
import { cookies } from "next/headers";
import { SESSION_COOKIE, experimentForUser, verifySessionToken } from "@/lib/auth";
import type { Experiment } from "@/lib/experiments";

/** The signed-in user and the experiment their account is bound to. */
export async function currentAccount(): Promise<{ user: string; experiment: Experiment }> {
  const user = verifySessionToken((await cookies()).get(SESSION_COOKIE)?.value);
  const experiment = user ? experimentForUser(user) : null;
  if (!user || !experiment) throw new Error("unauthorized");
  return { user, experiment };
}

export async function currentExperiment(): Promise<Experiment> {
  return (await currentAccount()).experiment;
}

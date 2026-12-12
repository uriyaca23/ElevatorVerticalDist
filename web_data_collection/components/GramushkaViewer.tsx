"use client";

import { useEffect, useRef, useState } from "react";

interface State {
  url: string | null;
  /** Where the PDF came from (lib/gramushka.ts): uploaded for this session, a shared plan, or the walk's plan. */
  source?: "session" | "shared" | "walk" | null;
  uploadUrl: string | null;
  error?: string;
}

const SOURCE_TEXT = {
  session: "PDF attached",
  shared: "shared building plan",
  walk: "the walk's building plan",
} as const;

export function GramushkaViewer({ sessionId }: { sessionId: number }) {
  const [state, setState] = useState<State | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  // null: not chosen yet. A PDF of this session (or the legacy shared plan)
  // opens by itself; the walk's building plan (5–25 MB) waits for a click.
  const [userOpen, setUserOpen] = useState<boolean | null>(null);
  const [opened, setOpened] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const open = userOpen ?? Boolean(state?.url && state.source !== "walk");

  const refresh = () =>
    fetch(`/api/sessions/${sessionId}/gramushka`, { cache: "no-store" })
      .then((r) => r.json() as Promise<State>)
      .then(setState);

  useEffect(() => {
    let alive = true;
    fetch(`/api/sessions/${sessionId}/gramushka`, { cache: "no-store" })
      .then((r) => r.json() as Promise<State>)
      .then((s) => alive && setState(s));
    return () => {
      alive = false;
    };
  }, [sessionId]);

  function upload(file: File) {
    if (!state?.uploadUrl) return;
    setUploadError(null);
    setProgress(0);
    // XHR rather than fetch for upload progress; plans are tens of MB.
    const xhr = new XMLHttpRequest();
    xhr.open("POST", state.uploadUrl);
    xhr.setRequestHeader("Content-Type", "application/pdf");
    xhr.upload.onprogress = (e) => e.lengthComputable && setProgress(e.loaded / e.total);
    xhr.onload = () => {
      setProgress(null);
      if (xhr.status >= 200 && xhr.status < 300) refresh();
      else setUploadError(`Upload failed (${xhr.status})`);
    };
    xhr.onerror = () => {
      setProgress(null);
      setUploadError("Upload failed (network error)");
    };
    xhr.send(file);
  }

  return (
    <details
      open={open}
      onToggle={(e) => {
        const now = e.currentTarget.open;
        if (now !== open) setUserOpen(now);
        if (now) setOpened(true);
      }}
      className="group rounded-lg border border-neutral-200 bg-white p-4"
    >
      <summary className="flex cursor-pointer list-none items-center gap-3">
        <span className="text-neutral-400 transition group-open:rotate-90">▶</span>
        <h2 className="font-semibold">Garamushka</h2>
        {state && !state.error && (
          <span className="text-sm text-neutral-500">
            {state.url ? SOURCE_TEXT[state.source ?? "session"] : "none yet"}
            {state.url && !open && !opened && " · open to load"}
          </span>
        )}
        <input
          ref={input}
          type="file"
          accept="application/pdf"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) upload(f);
            e.target.value = "";
          }}
        />
        {state && !state.error && (
          <button
            onClick={(e) => {
              e.preventDefault();
              input.current?.click();
            }}
            disabled={progress != null}
            title={
              state.url && state.source && state.source !== "session"
                ? "Upload a PDF for this recording only; it is shown instead of the building plan"
                : undefined
            }
            className="rounded-md border border-neutral-300 px-2.5 py-1 text-sm hover:bg-neutral-50 disabled:opacity-50"
          >
            {state.url && (state.source ?? "session") === "session" ? "Replace PDF" : "Upload PDF"}
          </button>
        )}
        {progress != null && <span className="text-sm text-neutral-500">Uploading… {Math.round(progress * 100)}%</span>}
        {uploadError && <span className="text-sm text-red-600">{uploadError}</span>}
      </summary>
      <div className="mt-3" />
      {!state && <p className="text-sm text-neutral-500">Checking…</p>}
      {state?.error && <p className="text-sm text-red-600">{state.error}</p>}
      {state && !state.error && !state.url && (
        <p className="text-sm text-neutral-500">No garamushka uploaded for this experiment yet.</p>
      )}
      {/* Mounted only once opened: an iframe loads its PDF even inside a closed <details>. */}
      {state?.url && (open || opened) && (
        <iframe src={state.url} title="Garamushka" className="h-[70vh] w-full rounded border border-neutral-200" />
      )}
    </details>
  );
}

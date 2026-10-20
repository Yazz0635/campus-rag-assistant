import { useState } from "react";
import ReactMarkdown from "react-markdown";
import type { ChatEntry as ChatEntryType } from "../types";

function formatSourceName(rawSource: string): string {
  // Turns "data\FFCS Academic Regulations 5.0.pdf" into "FFCS Academic Regulations 5.0"
  const fileName = rawSource.split(/[\\/]/).pop() || rawSource;
  return fileName.replace(/\.pdf$|\.txt$/i, "");
}

export function ChatEntry({ entry }: { entry: ChatEntryType }) {
  const [sourcesOpen, setSourcesOpen] = useState(false);

  return (
    <div className="animate-reveal">
      {/* Question, logged as an entry */}
      <div className="flex gap-3">
        <span className="mt-0.5 shrink-0 font-serif text-sm italic text-ink/50">Q.</span>
        <p className="font-serif text-lg leading-snug text-ink">{entry.question}</p>
      </div>

      {/* Answer, ruled like a citation block */}
      <div className="mt-3 border-l-2 border-rule pl-4">
        {entry.status === "pending" && (
          <p className="font-sans text-sm text-ink/50">Consulting the regulations…</p>
        )}

        {entry.status === "error" && (
          <p className="font-sans text-sm text-crimson">
            {entry.errorMessage || "Couldn't retrieve an answer. Try again."}
          </p>
        )}

        {entry.status === "done" && (
          <>
            <div className="font-sans text-[15px] leading-relaxed text-ink">
              <ReactMarkdown
                components={{
                  p: ({ children }) => <p className="mb-3 last:mb-0">{children}</p>,
                  ul: ({ children }) => (
                    <ul className="mb-3 list-disc space-y-1 pl-5">{children}</ul>
                  ),
                  ol: ({ children }) => (
                    <ol className="mb-3 list-decimal space-y-1 pl-5">{children}</ol>
                  ),
                  strong: ({ children }) => (
                    <strong className="font-semibold">{children}</strong>
                  ),
                }}
              >
                {entry.answer ?? ""}
              </ReactMarkdown>
            </div>

            {entry.sources.length > 0 && (
              <div className="mt-3">
                <button
                  onClick={() => setSourcesOpen((open) => !open)}
                  className="font-sans text-sm text-amber hover:text-crimson focus:outline-none focus-visible:ring-2 focus-visible:ring-crimson focus-visible:ring-offset-2 focus-visible:ring-offset-parchment rounded"
                  aria-expanded={sourcesOpen}
                >
                  § Sources ({entry.sources.length}) {sourcesOpen ? "− hide" : "+ show"}
                </button>

                {sourcesOpen && (
                  <ul className="mt-2 space-y-2 border-t border-rule pt-2">
                    {entry.sources.map((s, i) => (
                      <li key={i} className="font-sans text-sm text-ink/60">
                        <div className="flex items-center gap-2">
                          <span className="text-ink/80">
                            {formatSourceName(s.source)}
                            {s.page !== null ? `, p. ${s.page}` : ""}
                          </span>
                          {s.tier === "informal" && (
                            <span className="rounded-full border border-amber/50 px-2 py-0.5 text-[11px] font-medium uppercase tracking-wide text-amber">
                              Student-reported
                            </span>
                          )}
                        </div>
                        <p className="mt-1 border-l border-rule pl-3 text-[13px] italic text-ink/60">
                          {s.text}
                        </p>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
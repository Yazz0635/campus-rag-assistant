import { useEffect, useRef, useState } from "react";
import { Header } from "./components/Header";
import { ChatEntry } from "./components/ChatEntry";
import { Composer } from "./components/Composer";
import { createSession, askQuestion } from "./api";
import type { ChatEntry as ChatEntryType } from "./types";

function makeId(): string {
  return Math.random().toString(36).slice(2);
}

export default function App() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [entries, setEntries] = useState<ChatEntryType[]>([]);
  const [sessionError, setSessionError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    createSession()
      .then(setSessionId)
      .catch(() =>
        setSessionError(
          "Couldn't connect to the campus assistant service. Make sure the gateway and backend are running."
        )
      );
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [entries]);

  const isBusy = entries.some((e) => e.status === "pending");

  async function handleAsk(question: string) {
    const id = makeId();
    setEntries((prev) => [
      ...prev,
      { id, question, answer: null, sources: [], status: "pending" },
    ]);

    try {
      const result = await askQuestion(sessionId ?? "", question);
      setSessionId(result.sessionId);
      setEntries((prev) =>
        prev.map((e) =>
          e.id === id
            ? { ...e, answer: result.answer, sources: result.sources, status: "done" }
            : e
        )
      );
    } catch (err) {
      setEntries((prev) =>
        prev.map((e) =>
          e.id === id
            ? {
                ...e,
                status: "error",
                errorMessage:
                  err instanceof Error ? err.message : "Something went wrong.",
              }
            : e
        )
      );
    }
  }

  return (
    <div className="flex h-screen flex-col bg-parchment">
      <Header />

      <main ref={scrollRef} className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-column px-5 py-8">
          {sessionError && (
            <p className="mb-6 border-l-2 border-crimson pl-4 font-sans text-sm text-crimson">
              {sessionError}
            </p>
          )}

          {entries.length === 0 && !sessionError && (
            <div className="border-l-2 border-rule pl-4">
              <p className="font-serif text-lg text-ink/70">
                Ask a question about VIT's academic regulations or student code of
                conduct — attendance, grading, leave, malpractice, and more.
              </p>
            </div>
          )}

          <div className="space-y-8">
            {entries.map((entry) => (
              <ChatEntry key={entry.id} entry={entry} />
            ))}
          </div>
        </div>
      </main>

      <Composer onSubmit={handleAsk} disabled={isBusy || !!sessionError} />
    </div>
  );
}

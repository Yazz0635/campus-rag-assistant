import type { AskResponse } from "./types";

const GATEWAY_URL = import.meta.env.VITE_GATEWAY_URL || "http://127.0.0.1:4000";

export async function createSession(): Promise<string> {
  const response = await fetch(`${GATEWAY_URL}/api/session`, { method: "POST" });
  if (!response.ok) {
    throw new Error("Could not start a session with the campus assistant.");
  }
  const data = await response.json();
  return data.sessionId;
}

export async function askQuestion(
  sessionId: string,
  question: string
): Promise<AskResponse> {
  const response = await fetch(`${GATEWAY_URL}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sessionId, question }),
  });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`The assistant couldn't answer that (${response.status}). ${body}`);
  }

  return response.json();
}

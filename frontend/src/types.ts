export interface Source {
  text: string;
  source: string;
  page: number | null;
  tier: "official" | "informal";
}

export interface AskResponse {
  sessionId: string;
  answer: string;
  sources: Source[];
}

export interface ChatEntry {
  id: string;
  question: string;
  answer: string | null;
  sources: Source[];
  status: "pending" | "done" | "error";
  errorMessage?: string;
}
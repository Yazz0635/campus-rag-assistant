import { useState, type FormEvent, type KeyboardEvent } from "react";

interface ComposerProps {
  onSubmit: (question: string) => void;
  disabled: boolean;
}

export function Composer({ onSubmit, disabled }: ComposerProps) {
  const [value, setValue] = useState("");

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSubmit(trimmed);
    setValue("");
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="border-t border-navy/15 bg-parchment px-5 py-4"
    >
      <div className="mx-auto flex max-w-column items-end gap-3">
        <textarea
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          rows={1}
          placeholder="Ask about attendance, leave, grading, conduct…"
          className="flex-1 resize-none rounded-none border border-navy/20 bg-white/60 px-3 py-2 font-sans text-[15px] text-ink placeholder:text-ink/40 focus:border-navy focus:outline-none"
        />
        <button
          type="submit"
          disabled={disabled || !value.trim()}
          className="shrink-0 bg-crimson px-5 py-2 font-serif text-[15px] text-parchment transition-colors hover:bg-crimson/90 disabled:cursor-not-allowed disabled:bg-crimson/40"
        >
          Ask
        </button>
      </div>
    </form>
  );
}

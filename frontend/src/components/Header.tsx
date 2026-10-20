export function Header() {
  return (
    <header className="bg-navy border-b border-white/10">
      <div className="max-w-column mx-auto flex items-center gap-4 px-5 py-5">
        <div
          className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full border-2 border-amber font-serif text-lg text-amber"
          aria-hidden="true"
        >
          CA
        </div>
        <div>
          <h1 className="font-serif text-xl text-parchment">Campus Assistant</h1>
          <p className="font-sans text-sm text-parchment/60">
            Academic regulations &amp; student conduct, on record
          </p>
        </div>
      </div>
    </header>
  );
}

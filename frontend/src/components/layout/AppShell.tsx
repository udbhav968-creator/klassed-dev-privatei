import { useState, type ReactNode } from "react";

type View = "dashboard" | "exam";
interface AppShellProps {
  children: ReactNode;
  activeView: View;
  onNavigate: (view: View) => void;
  studentId: string;
  onLogout: () => void;
}
const navItems: { key: View; label: string; icon: string }[] = [
  { key: "dashboard", label: "Dashboard", icon: "M3 12l9-9 9 9M5 10v10a1 1 0 001 1h3v-6h6v6h3a1 1 0 001-1V10" },
  { key: "exam", label: "Practice Paper", icon: "M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4" },
];
export function AppShell({ children, activeView, onNavigate, studentId, onLogout }: AppShellProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const nav = (mobile = false) => navItems.map((item) => <button key={item.key} onClick={() => { onNavigate(item.key); setMobileMenuOpen(false); }} aria-current={activeView === item.key ? "page" : undefined} className={`focus-ring flex items-center gap-3 rounded-xl px-3 py-3 text-sm font-semibold transition ${activeView === item.key ? "bg-midnight-950 text-white shadow-sm" : "text-midnight-700 hover:bg-brand-blue/8"} ${mobile ? "w-full" : "w-full"}`}><svg className="h-4 w-4 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}><path strokeLinecap="round" strokeLinejoin="round" d={item.icon}/></svg>{item.label}<span className="ml-auto text-xs opacity-60">{activeView === item.key ? "●" : ""}</span></button>);
  return <div className="min-h-screen bg-surface text-midnight-950">
    <aside className="fixed inset-y-0 left-0 z-20 hidden w-64 flex-col border-r border-midnight-900/[0.07] bg-white px-5 py-6 lg:flex">
      <div className="mb-10 flex h-12 items-center px-1"><img src="/klassed-logo.png" alt="Klassed" className="h-auto max-h-10 w-auto max-w-[190px] object-contain"/></div>
      <nav className="flex flex-1 flex-col gap-2">{nav()}</nav>
      <div className="rounded-xl border border-midnight-900/[0.07] bg-midnight-900/[0.025] px-3 py-3">
        <p className="text-xs font-medium text-midnight-700/60">Signed in as</p>
        <p className="mt-1 truncate text-sm font-semibold text-midnight-950">{studentId}</p>
        <p className="mt-1 text-[11px] leading-4 text-midnight-700/50">Student account</p>
        <button
          type="button"
          onClick={onLogout}
          className="mt-3 flex w-full items-center justify-center gap-2 rounded-lg border border-red-200 bg-white px-3 py-2 text-sm font-medium text-red-600 transition-colors hover:bg-red-50"
        >
          <span aria-hidden="true">↪</span>
          Switch Account / Logout
        </button>
        <p className="mt-2 text-center text-[10px] text-midnight-700/50">
          Your progress and account data will remain saved.
        </p>
      </div>
    </aside>
    <header className="sticky top-0 z-30 border-b border-midnight-900/[0.07] bg-white/95 px-4 py-3 backdrop-blur lg:hidden">
      <div className="flex items-center justify-between gap-3"><img src="/klassed-logo.png" alt="Klassed" className="h-8 w-auto max-w-[150px] object-contain"/><button type="button" aria-expanded={mobileMenuOpen} aria-label="Toggle navigation" onClick={() => setMobileMenuOpen((v) => !v)} className="focus-ring rounded-lg border border-midnight-900/10 px-3 py-2 text-sm font-medium text-midnight-900">{mobileMenuOpen ? "Close" : "Menu"}</button></div>
      {mobileMenuOpen && <nav className="mt-3 grid gap-2">{nav(true)}</nav>}
    </header>
    <main className="min-w-0 lg:pl-64"><div className="mx-auto w-full max-w-[1440px] px-4 py-5 sm:px-6 sm:py-7 lg:px-8 lg:py-9">{children}</div></main>
  </div>;
}

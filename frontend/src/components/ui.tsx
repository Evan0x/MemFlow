import type { ReactNode } from 'react'
import { Activity, CircleDashed, Info, Loader2 } from 'lucide-react'

export function MetricCard({ label, value, detail, icon: Icon = Activity, tone = 'violet' }: { label: string; value: string; detail?: string; icon?: typeof Activity; tone?: 'violet' | 'green' | 'amber' }) {
  const colors = { violet: 'text-violet-400 bg-violet-400/10', green: 'text-emerald-400 bg-emerald-400/10', amber: 'text-amber-400 bg-amber-400/10' }
  return <div className="rounded-lg border border-zinc-800 bg-[#111113] p-4">
    <div className="flex items-center justify-between gap-2"><span className="flex items-center gap-1 text-xs font-medium uppercase tracking-wider text-zinc-400">{label}{detail && <span className="metric-help relative inline-flex" tabIndex={0} role="note" aria-label={`${label}: ${detail}`}><Info size={13} aria-hidden="true"/><span className="metric-help-text pointer-events-none absolute bottom-full left-0 z-10 mb-2 hidden w-52 rounded border border-zinc-700 bg-zinc-900 p-2 text-left text-xs font-normal normal-case tracking-normal text-zinc-100 shadow-lg">{detail}</span></span>}</span><span className={`rounded-md p-2 ${colors[tone]}`}><Icon size={15} aria-hidden="true"/></span></div>
    <div className="mono mt-4 text-2xl font-medium tracking-tight text-zinc-100">{value}</div>
    {detail && <div className="mt-1 text-xs text-zinc-400">{detail}</div>}
  </div>
}

export function StatusIndicator({ status, label }: { status: 'online' | 'offline' | 'busy' | 'idle'; label: string }) {
  const active = status === 'online' || status === 'busy'; const color = active ? 'bg-emerald-400' : status === 'offline' ? 'bg-red-400' : 'bg-zinc-500'
  return <span role="status" className="inline-flex items-center gap-2 text-xs text-zinc-300"><span className={`h-2 w-2 rounded-full ${color} ${status === 'busy' ? 'animate-pulse' : ''}`} aria-hidden="true"/>{label}</span>
}

export function Panel({ title, description, children, action }: { title: string; description?: string; children: ReactNode; action?: ReactNode }) {
  return <section className="rounded-lg border border-zinc-800 bg-[#111113]">
    <div className="flex flex-wrap items-start justify-between gap-3 border-b border-zinc-800/80 px-5 py-4"><div><h2 className="text-sm font-medium text-zinc-200">{title}</h2>{description && <p className="mt-1 text-xs text-zinc-400">{description}</p>}</div>{action}</div>
    <div className="p-5">{children}</div>
  </section>
}

export function EmptyState({ title, description, loading = false }: { title: string; description: string; loading?: boolean }) {
  return <div role={loading ? 'status' : undefined} className="flex min-h-40 flex-col items-center justify-center text-center"><div className="mb-3 rounded-full border border-zinc-800 bg-zinc-900 p-3 text-zinc-400">{loading ? <Loader2 className="animate-spin" size={18} /> : <CircleDashed size={18} />}</div><p className="text-sm text-zinc-200">{title}</p><p className="mt-1 max-w-sm text-xs text-zinc-400">{description}</p></div>
}

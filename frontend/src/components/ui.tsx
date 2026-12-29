import type { ReactNode } from 'react'
import { Activity, AlertCircle, CheckCircle2, CircleDashed, Loader2 } from 'lucide-react'

export function MetricCard({ label, value, detail, icon: Icon = Activity, tone = 'violet' }: { label: string; value: string; detail?: string; icon?: typeof Activity; tone?: 'violet' | 'green' | 'amber' }) {
  const colors = { violet: 'text-violet-400 bg-violet-400/10', green: 'text-emerald-400 bg-emerald-400/10', amber: 'text-amber-400 bg-amber-400/10' }
  return <div className="rounded-lg border border-zinc-800 bg-[#111113] p-4">
    <div className="flex items-center justify-between"><span className="text-xs font-medium uppercase tracking-wider text-zinc-500">{label}</span><span className={`rounded-md p-2 ${colors[tone]}`}><Icon size={15} /></span></div>
    <div className="mono mt-4 text-2xl font-medium tracking-tight text-zinc-100">{value}</div>
    {detail && <div className="mt-1 text-xs text-zinc-500">{detail}</div>}
  </div>
}

export function StatusIndicator({ status, label }: { status: 'online' | 'offline' | 'busy' | 'idle'; label: string }) {
  const active = status === 'online' || status === 'busy'; const color = active ? 'bg-emerald-400' : status === 'offline' ? 'bg-red-400' : 'bg-zinc-500'
  return <span className="inline-flex items-center gap-2 text-xs text-zinc-400"><span className={`h-2 w-2 rounded-full ${color} ${status === 'busy' ? 'animate-pulse' : ''}`} />{label}</span>
}

export function Panel({ title, description, children, action }: { title: string; description?: string; children: ReactNode; action?: ReactNode }) {
  return <section className="rounded-lg border border-zinc-800 bg-[#111113]">
    <div className="flex items-start justify-between border-b border-zinc-800/80 px-5 py-4"><div><h2 className="text-sm font-medium text-zinc-200">{title}</h2>{description && <p className="mt-1 text-xs text-zinc-500">{description}</p>}</div>{action}</div>
    <div className="p-5">{children}</div>
  </section>
}

export function EmptyState({ title, description, loading = false }: { title: string; description: string; loading?: boolean }) {
  return <div className="flex min-h-40 flex-col items-center justify-center text-center"><div className="mb-3 rounded-full border border-zinc-800 bg-zinc-900 p-3 text-zinc-600">{loading ? <Loader2 className="animate-spin" size={18} /> : <CircleDashed size={18} />}</div><p className="text-sm text-zinc-300">{title}</p><p className="mt-1 max-w-sm text-xs text-zinc-600">{description}</p></div>
}

export function Availability({ available, reason }: { available: boolean; reason?: string | null }) { return available ? <span className="text-zinc-100">Available</span> : <span className="inline-flex items-center gap-1 text-zinc-600" title={reason || undefined}><AlertCircle size={13} />Unavailable</span> }
export function ConnectedIcon({ connected }: { connected: boolean }) { return connected ? <CheckCircle2 size={14} className="text-emerald-400" /> : <AlertCircle size={14} className="text-red-400" /> }

import { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { Activity, BarChart3, Boxes, BrainCircuit, ChevronLeft, ChevronRight, Cpu, GitBranch, Menu, Settings, SlidersHorizontal, X } from 'lucide-react'
import { useRuntimeStore } from '../store/useRuntimeStore'
import { api } from '../lib/api'
import type { InferenceSession, TelemetryResponse } from '../types/api'
import { StatusIndicator } from './ui'

const links = [
  ['/', 'Overview', Activity], ['/memory', 'Memory', Boxes], ['/execution', 'Execution Graph', GitBranch], ['/policies', 'Optimization Policies', SlidersHorizontal], ['/playground', 'Inference Playground', BrainCircuit], ['/benchmarks', 'Benchmarks', BarChart3], ['/settings', 'Settings', Settings],
] as const

export function Layout() {
  const [collapsed, setCollapsed] = useState(false); const [mobile, setMobile] = useState(false)
  const { connection, health, config, refresh } = useRuntimeStore()
  useEffect(() => { refresh(); const timer = window.setInterval(refresh, 2000); return () => window.clearInterval(timer) }, [refresh])
  useEffect(() => {
    let active = true; let socket: WebSocket | null = null; let retry = 500; let timer: number | undefined
    const connect = () => { if (!active) return; socket = new WebSocket(api.metricsSocket()); socket.onopen = () => { retry = 500 }; socket.onmessage = event => { try { const payload = JSON.parse(event.data); const telemetry = payload.telemetry as TelemetryResponse; if (telemetry) useRuntimeStore.getState().applyTelemetry(telemetry); if (payload.session) useRuntimeStore.getState().applySession(payload.session as InferenceSession) } catch { /* ignore malformed telemetry */ } }; socket.onclose = () => { useRuntimeStore.setState({ connection: 'disconnected' }); if (active) { timer = window.setTimeout(connect, retry); retry = Math.min(retry * 2, 10000) } }; socket.onerror = () => socket?.close() }
    connect(); return () => { active = false; if (timer) window.clearTimeout(timer); socket?.close() }
  }, [])
  const sidebar = <aside className={`${collapsed ? 'w-[72px]' : 'w-64'} flex-shrink-0 border-r border-zinc-800 bg-[#0c0c0e] transition-all duration-200 max-md:fixed max-md:inset-y-0 max-md:left-0 max-md:z-30 ${mobile ? 'max-md:translate-x-0' : 'max-md:-translate-x-full'}`}>
    <div className="flex h-16 items-center gap-3 border-b border-zinc-800 px-4"><div className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet-500 text-white"><Cpu size={17} /></div>{!collapsed && <span className="font-semibold tracking-tight text-zinc-100">MemFlow</span>}<button onClick={() => setMobile(false)} className="ml-auto hidden text-zinc-500 max-md:block"><X size={18} /></button></div>
    <nav className="space-y-1 p-3">{links.map(([to, label, Icon]) => <NavLink key={to} to={to} end={to === '/'} onClick={() => setMobile(false)} className={({ isActive }) => `flex items-center gap-3 rounded-md px-3 py-2.5 text-sm transition ${isActive ? 'bg-violet-500/10 text-violet-300' : 'text-zinc-500 hover:bg-zinc-900 hover:text-zinc-200'}`}><Icon size={17} /><span className={collapsed ? 'md:hidden' : ''}>{label}</span></NavLink>)}</nav>
    <button onClick={() => setCollapsed(!collapsed)} className="absolute bottom-4 right-3 rounded-md border border-zinc-800 p-2 text-zinc-600 hover:text-zinc-300 max-md:hidden">{collapsed ? <ChevronRight size={15} /> : <ChevronLeft size={15} />}</button>
  </aside>
  return <div className="flex min-h-screen bg-[#09090b] text-zinc-100">{sidebar}{mobile && <div onClick={() => setMobile(false)} className="fixed inset-0 z-20 bg-black/60 md:hidden" />}<main className="min-w-0 flex-1"><header className="flex h-16 items-center justify-between border-b border-zinc-800 bg-[#09090b] px-5"><div className="flex items-center gap-3"><button onClick={() => setMobile(true)} className="text-zinc-500 md:hidden"><Menu size={20} /></button><div className="hidden text-sm text-zinc-500 md:block">Infrastructure / <span className="text-zinc-300">Console</span></div></div><div className="flex items-center gap-5"><StatusIndicator status={connection === 'connected' ? (health?.status === 'running' ? 'busy' : 'online') : 'offline'} label={connection === 'connected' ? (health?.status === 'running' ? 'Inference running' : 'Backend connected') : 'Backend disconnected'} /><span className="hidden text-xs text-zinc-500 sm:inline">{String(config?.config.model || 'gpt2')} · CPU</span><span className="mono hidden text-xs text-zinc-600 lg:inline">{health?.session_id ? health.session_id.slice(0, 8) : 'no session'}</span></div></header><Outlet /></main></div>
}

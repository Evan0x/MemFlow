import { Suspense, useEffect, useRef, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { Activity, BarChart3, BrainCircuit, ChevronLeft, ChevronRight, Code2, GitBranch, Menu, MemoryStick, Play, ServerCog, Settings2, SlidersHorizontal, X } from 'lucide-react'
import { api } from '../lib/api'
import { useRuntimeStore } from '../store/useRuntimeStore'
import { useDemoStore } from '../store/useDemoStore'
import type { InferenceSession, TelemetryResponse } from '../types/api'
import { EmptyState, StatusIndicator } from './ui'

const navigation = [
  { to: '/', label: 'Overview', icon: Activity },
  { to: '/serving', label: 'Serving Overview', icon: ServerCog },
  { to: '/memory', label: 'Memory', icon: MemoryStick },
  { to: '/execution', label: 'Execution Graph', icon: GitBranch },
  { to: '/policies', label: 'Optimization Policies', icon: SlidersHorizontal },
  { to: '/playground', label: 'Inference Playground', icon: Play },
  { to: '/benchmarks', label: 'Benchmarks', icon: BarChart3 },
  { to: '/settings', label: 'Settings', icon: Settings2 },
]

export function Layout() {
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [isMobile, setIsMobile] = useState(() => window.matchMedia('(max-width: 1023px)').matches)
  const menuButton = useRef<HTMLButtonElement>(null)
  const closeButton = useRef<HTMLButtonElement>(null)
  const sidebar = useRef<HTMLElement>(null)
  const location = useLocation()
  const mode = useDemoStore(state => state.mode)
  const setMode = useDemoStore(state => state.setMode)
  const { connection, stream, health, session, config, models, error, refresh, poll } = useRuntimeStore()

  useEffect(() => { setMobileOpen(false) }, [location.pathname])
  useEffect(() => { const query = window.matchMedia('(max-width: 1023px)'); const changed = () => setIsMobile(query.matches); query.addEventListener('change', changed); return () => query.removeEventListener('change', changed) }, [])
  useEffect(() => {
    if (!mobileOpen) return
    closeButton.current?.focus()
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { setMobileOpen(false); menuButton.current?.focus() }
      if (event.key !== 'Tab') return
      const focusable = sidebar.current?.querySelectorAll<HTMLElement>('a[href], button:not([disabled])')
      if (!focusable?.length) return
      const first = focusable[0], last = focusable[focusable.length - 1]
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus() }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [mobileOpen])

  useEffect(() => {
    if (mode === 'demo') return
    if (!api.backendConfigured()) {
      useRuntimeStore.setState({ connection: 'disconnected', stream: 'disconnected', error: 'Live backend URL is not configured.' })
      return
    }
    void refresh()
    const onVisible = () => { if (!document.hidden) { void refresh(); void poll() } }
    const fast = window.setInterval(() => { if (!document.hidden) void poll() }, 2000)
    const slow = window.setInterval(() => { if (!document.hidden) void refresh() }, 30000)
    document.addEventListener('visibilitychange', onVisible)
    return () => { window.clearInterval(fast); window.clearInterval(slow); document.removeEventListener('visibilitychange', onVisible) }
  }, [mode, refresh, poll])

  useEffect(() => {
    if (mode === 'demo') return
    if (!api.backendConfigured()) {
      useRuntimeStore.setState({ connection: 'disconnected', stream: 'disconnected', error: 'Live backend URL is not configured.' })
      return
    }
    let active = true
    let socket: WebSocket | null = null
    let retry: number | undefined
    let attempts = 0
    const connect = () => {
      if (!active) return
      useRuntimeStore.setState({ stream: 'connecting' })
      socket = new WebSocket(api.metricsSocket())
      socket.onopen = () => { if (!active) return; attempts = 0; useRuntimeStore.setState({ stream: 'connected' }); void useRuntimeStore.getState().refresh() }
      socket.onmessage = event => {
        if (!active) return
        try {
          const frame = JSON.parse(event.data) as { telemetry?: TelemetryResponse; session?: InferenceSession | null }
          if (frame.telemetry) useRuntimeStore.getState().applyTelemetry(frame.telemetry)
          if (frame.session) useRuntimeStore.getState().applySession(frame.session)
        } catch { /* Discard malformed frames and retain the last valid sample. */ }
      }
      socket.onclose = () => {
        if (!active) return
        useRuntimeStore.setState({ stream: 'disconnected' })
        retry = window.setTimeout(connect, Math.min(30000, 1000 * 2 ** Math.min(attempts++, 5)))
      }
      socket.onerror = () => socket?.close()
    }
    connect()
    return () => { active = false; if (retry !== undefined) window.clearTimeout(retry); socket?.close() }
  }, [mode])

  const selectedModel = session?.model_id || String(config?.config.model || models?.models.find(model => model.available)?.id || 'Unavailable')
  const status = health?.status || session?.status || 'idle'
  return <div className="min-h-screen bg-[#09090b] text-zinc-100">
    <a href="#main-content" className="skip-link">Skip to main content</a>
    {mobileOpen && <button className="fixed inset-0 z-30 bg-black/70 lg:hidden" aria-label="Close navigation" onClick={() => setMobileOpen(false)}/>}
    <aside ref={sidebar} className={`fixed inset-y-0 left-0 z-40 flex flex-col border-r border-zinc-800 bg-[#111113] transition-[transform,width] duration-150 lg:translate-x-0 ${mobileOpen ? 'translate-x-0' : '-translate-x-full'} w-64 ${collapsed ? 'lg:w-[72px]' : 'lg:w-64'}`} role={mobileOpen && isMobile ? 'dialog' : undefined} aria-modal={mobileOpen && isMobile ? true : undefined} aria-label="Primary navigation" inert={!mobileOpen && isMobile}>
      <div className="flex h-16 items-center justify-between border-b border-zinc-800 px-4">
        <NavLink to="/" className="flex min-w-0 items-center gap-3" aria-label="MemFlow Console home"><span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-violet-500/40 bg-violet-500/10 text-violet-300"><BrainCircuit size={20}/></span><span className={`truncate text-sm font-semibold tracking-tight ${collapsed ? 'lg:hidden' : ''}`}>MemFlow <span className="text-zinc-400">Console</span></span></NavLink>
        <button ref={closeButton} className="rounded-md p-2 text-zinc-400 hover:bg-zinc-800 lg:hidden" aria-label="Close menu" onClick={() => { setMobileOpen(false); menuButton.current?.focus() }}><X size={18}/></button>
      </div>
      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-5" aria-label="Pages">{navigation.map(({ to, label, icon: Icon }) => <NavLink key={to} to={to} end={to === '/'} title={collapsed ? label : undefined} className={({ isActive }) => `flex min-h-10 items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors ${isActive ? 'bg-violet-500/15 text-violet-200' : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100'}`}><Icon size={17} className="shrink-0" aria-hidden="true"/><span className={collapsed ? 'lg:sr-only' : ''}>{label}</span></NavLink>)}</nav>
      <div className="border-t border-zinc-800 px-3 py-3"><a href="https://github.com/Evan0x/MemFlow" target="_blank" rel="noreferrer" title="MemFlow on GitHub" className="flex min-h-9 items-center gap-3 rounded-md px-3 py-2 text-xs text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200"><Code2 size={16} className="shrink-0" aria-hidden="true"/><span className={collapsed ? 'lg:sr-only' : ''}>GitHub repository</span></a></div>
      <button className="hidden h-12 items-center justify-center border-t border-zinc-800 text-zinc-400 hover:text-zinc-100 lg:flex" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-expanded={!collapsed} onClick={() => setCollapsed(!collapsed)}>{collapsed ? <ChevronRight size={16}/> : <ChevronLeft size={16}/>}</button>
    </aside>
    <div className={`min-w-0 transition-[margin] duration-150 ${collapsed ? 'lg:ml-[72px]' : 'lg:ml-64'}`}>
      <header className="sticky top-0 z-20 flex min-h-16 items-center justify-between gap-3 border-b border-zinc-800 bg-[#09090b]/95 px-4 backdrop-blur sm:px-8">
        <div className="flex min-w-0 items-center gap-3"><button ref={menuButton} className="rounded-md p-2 text-zinc-300 hover:bg-zinc-800 lg:hidden" aria-label="Open menu" aria-expanded={mobileOpen} onClick={() => setMobileOpen(true)}><Menu size={19}/></button><span className="truncate text-sm font-medium text-zinc-200">MemFlow Console</span></div>
        <div className="flex items-center gap-3 sm:gap-5"><div className="flex rounded-md border border-zinc-800 p-0.5 text-[11px]" role="group" aria-label="Telemetry mode"><button onClick={() => setMode('demo')} aria-pressed={mode === 'demo'} className={`rounded px-2.5 py-1.5 ${mode === 'demo' ? 'bg-violet-500/20 text-violet-200' : 'text-zinc-500 hover:text-zinc-200'}`}>Demo</button><button onClick={() => setMode('live')} aria-pressed={mode === 'live'} className={`rounded px-2.5 py-1.5 ${mode === 'live' ? 'bg-emerald-500/20 text-emerald-200' : 'text-zinc-500 hover:text-zinc-200'}`}>Live</button></div><span className="hidden max-w-40 truncate text-xs text-zinc-400 sm:block" title={selectedModel}>{selectedModel}</span>{mode === 'live' && <><span className="hidden text-xs text-zinc-400 md:block">{String(session?.runtime.resolved_device || session?.runtime.device || config?.config.device || 'cpu').toUpperCase()}</span><StatusIndicator status={connection === 'connected' ? status === 'running' ? 'busy' : 'online' : 'offline'} label={connection === 'checking' ? 'Connecting' : connection === 'connected' ? status : 'Disconnected'}/><span className="hidden text-xs text-zinc-400 xl:inline">Stream: {stream}</span></>}</div>
      </header>
      {mode === 'demo' && <DemoPlayback/>}
      {mode === 'live' && connection === 'disconnected' && <div role="alert" className="flex flex-wrap items-center justify-between gap-3 border-b border-amber-500/30 bg-amber-500/10 px-5 py-3 text-xs text-amber-200 sm:px-8"><span>Backend unavailable{error ? `: ${error}` : '.'} Recorded Demo Mode is available offline.</span><div className="flex gap-2"><button className="rounded border border-amber-400/40 px-2 py-1 hover:bg-amber-400/10" onClick={() => void refresh()}>Retry connection</button><button className="rounded bg-amber-300/15 px-2 py-1 text-amber-100" onClick={() => setMode('demo')}>Switch to Demo</button></div></div>}
      {connection === 'connected' && stream === 'disconnected' && <div role="status" className="border-b border-zinc-800 bg-zinc-900 px-5 py-2 text-xs text-zinc-300 sm:px-8">Live stream interrupted. REST polling continues while reconnection is attempted.</div>}
      <main id="main-content" tabIndex={-1}><Suspense fallback={<div className="p-8"><EmptyState loading title="Loading page" description="Loading console components."/></div>}><Outlet/></Suspense></main>
    </div>
  </div>
}

function DemoPlayback() {
  const state = useDemoStore()
  useEffect(() => { void state.loadCatalog() }, [])
  useEffect(() => {
    if (!state.playing || !state.recording) return
    const timer = window.setInterval(state.advance, Math.max(80, 500 / state.speed))
    return () => window.clearInterval(timer)
  }, [state.playing, state.recording, state.speed, state.advance])
  const current = state.scenarios.find(item => item.id === state.scenarioId)
  const total = state.recording?.samples.length || 0
  const progress = total > 1 ? state.sampleIndex / (total - 1) : 0
  return <section className="border-b border-violet-500/25 bg-violet-500/[0.06] px-5 py-3 sm:px-8" aria-label="Recorded demonstration controls">
    <div className="flex flex-wrap items-center gap-3">
      <span className="rounded bg-violet-400/15 px-2 py-1 text-[10px] font-semibold tracking-wide text-violet-200">RECORDED DATA</span>
      <label className="text-xs text-zinc-400">Scenario <select aria-label="Demonstration scenario" value={state.scenarioId} onChange={event => void state.selectScenario(event.target.value)} className="ml-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-xs text-zinc-200">{state.scenarios.map(item => <option key={item.id} value={item.id} disabled={!item.available}>{item.title}{item.available ? '' : ' · unavailable'}</option>)}</select></label>
      <div className="flex items-center gap-1"><button disabled={!total} onClick={() => state.setPlaying(!state.playing)} className="rounded border border-zinc-700 px-2.5 py-1.5 text-xs text-zinc-200 disabled:opacity-40">{state.playing ? 'Pause' : 'Play'}</button><button disabled={!total} onClick={() => { state.setPlaying(false); state.setIndex(0) }} className="rounded border border-zinc-700 px-2.5 py-1.5 text-xs text-zinc-300 disabled:opacity-40">Restart</button></div>
      <label className="text-[11px] text-zinc-500">Speed <select value={state.speed} onChange={event => state.setSpeed(Number(event.target.value))} className="ml-1 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-xs text-zinc-300"><option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option><option value={4}>4×</option></select></label>
      <span className="ml-auto text-[10px] text-zinc-500">{state.recording ? `${state.sampleIndex + 1} / ${total} samples` : state.catalogLoading ? 'Loading local recordings…' : 'No recording selected'}</span>
    </div>
    <input aria-label="Recorded timeline position" className="mt-2 h-1.5 w-full cursor-pointer accent-violet-400" type="range" min={0} max={Math.max(0, total - 1)} value={state.sampleIndex} disabled={!total} onChange={event => { state.setPlaying(false); state.setIndex(Number(event.target.value)) }}/>
    <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-1 text-[11px] text-zinc-500"><span className="max-w-3xl">{state.catalogError || state.recordingError || current?.description || 'Recorded local inference telemetry.'}</span><span>{current?.metadata?.model || 'Model unavailable'} · {current?.metadata?.recorded_at ? new Date(current.metadata.recorded_at).toLocaleString() : 'date unavailable'} · {String(current?.metadata?.hardware?.platform || 'hardware metadata unavailable')}</span></div>
    {current?.concepts.length ? <p className="mt-1 text-[10px] text-zinc-600">Concepts: {current.concepts.join(' · ')}. Replay controls and serving actions are read-only while this recording is active.</p> : null}
  </section>
}

import { lazy } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'

const Overview = lazy(() => import('./pages').then(module => ({ default: module.Overview })))
const Memory = lazy(() => import('./pages').then(module => ({ default: module.Memory })))
const Settings = lazy(() => import('./pages').then(module => ({ default: module.Settings })))
const ExecutionGraphPage = lazy(() => import('./ExecutionGraphPage').then(module => ({ default: module.ExecutionGraphPage })))
const PoliciesPage = lazy(() => import('./PoliciesPage').then(module => ({ default: module.PoliciesPage })))
const PlaygroundPage = lazy(() => import('./PlaygroundPage').then(module => ({ default: module.PlaygroundPage })))
const BenchmarksPage = lazy(() => import('./BenchmarksPage').then(module => ({ default: module.BenchmarksPage })))
const ServingPage = lazy(() => import('./ServingPage').then(module => ({ default: module.ServingPage })))

export default function App() { return <Routes><Route element={<Layout/>}><Route path="/" element={<Overview/>}/><Route path="/serving" element={<ServingPage/>}/><Route path="/memory" element={<Memory/>}/><Route path="/execution" element={<ExecutionGraphPage/>}/><Route path="/policies" element={<PoliciesPage/>}/><Route path="/playground" element={<PlaygroundPage/>}/><Route path="/benchmarks" element={<BenchmarksPage/>}/><Route path="/settings" element={<Settings/>}/><Route path="*" element={<Navigate to="/" replace/>}/></Route></Routes> }

import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { Benchmarks, Memory, Overview, Settings } from './pages'
import { ExecutionGraphPage } from './ExecutionGraphPage'
import { PoliciesPage } from './PoliciesPage'
import { PlaygroundPage } from './PlaygroundPage'

export default function App() { return <Routes><Route element={<Layout/>}><Route path="/" element={<Overview/>}/><Route path="/memory" element={<Memory/>}/><Route path="/execution" element={<ExecutionGraphPage/>}/><Route path="/policies" element={<PoliciesPage/>}/><Route path="/playground" element={<PlaygroundPage/>}/><Route path="/benchmarks" element={<Benchmarks/>}/><Route path="/settings" element={<Settings/>}/><Route path="*" element={<Navigate to="/" replace/>}/></Route></Routes> }

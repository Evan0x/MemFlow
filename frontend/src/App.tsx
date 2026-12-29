import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { Benchmarks, Memory, Overview, Playground, Policies, Settings } from './pages'
import { ExecutionGraphPage } from './ExecutionGraphPage'

export default function App() { return <Routes><Route element={<Layout/>}><Route path="/" element={<Overview/>}/><Route path="/memory" element={<Memory/>}/><Route path="/execution" element={<ExecutionGraphPage/>}/><Route path="/policies" element={<Policies/>}/><Route path="/playground" element={<Playground/>}/><Route path="/benchmarks" element={<Benchmarks/>}/><Route path="/settings" element={<Settings/>}/><Route path="*" element={<Navigate to="/" replace/>}/></Route></Routes> }

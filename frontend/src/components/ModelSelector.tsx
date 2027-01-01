import { Zap, ScanLine, Columns2, SlidersHorizontal, ArrowRight, LoaderCircle } from 'lucide-react'
import type { AnalysisMode } from '../types/api'

const options = [
  ['fast', 'Fast', 'LeafCNN', Zap],
  ['accurate', 'Accurate', 'ResNet18', ScanLine],
  ['compare', 'Compare', 'Both models', Columns2]
] as const

export default function ModelSelector({ mode, select, busy, ready, run, cam, toggle }: {
  mode: AnalysisMode, select: (mode: AnalysisMode) => void, busy: boolean,
  ready: boolean, run: () => void, cam: boolean, toggle: () => void
}) {
  return <section className="panel settings">
    <h2><SlidersHorizontal/> Analysis settings</h2>
    {options.map(([id, label, model, Icon]) =>
      <label className="option" key={id}>
        <Icon size={20}/><b>{label}</b><small>{model}</small>
        <input type="radio" name="mode" checked={mode === id} onChange={() => select(id)}/>
      </label>)}
    <label className="toggle">Show Grad-CAM
      <input type="checkbox" role="switch" checked={cam} onChange={toggle}/>
    </label>
    <button className="primary" disabled={!ready || busy} onClick={run}>
      {busy ? <>Analyzing… <LoaderCircle className="spin"/></> : <>Analyze image <ArrowRight size={19}/></>}
    </button>
  </section>
}

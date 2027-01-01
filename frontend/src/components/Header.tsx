import { useEffect, useRef, useState } from 'react'
import { Leaf, X, Layers } from 'lucide-react'
import { health, models } from '../api/client'
import type { Models } from '../types/api'

export default function Header() {
  const dialog = useRef<HTMLDialogElement>(null)
  const [status, setStatus] = useState('Connecting')
  const [info, setInfo] = useState<Models>()
  useEffect(() => {
    const controller = new AbortController()
    async function check() {
      try {
        const data = await health(controller.signal)
        setStatus(data.status === 'ok' && data.models_loaded >= 2 ? 'API online' : 'Loading models')
        setInfo(await models(controller.signal))
      } catch {
        if (!controller.signal.aborted) setStatus('API unavailable')
      }
    }
    check()
    const timer = setInterval(check, 20000)
    return () => { controller.abort(); clearInterval(timer) }
  }, [])

  return <header><div className="wrap bar">
    <strong className="brand"><i><Leaf /></i>LeafVision</strong>
    <button className="models" onClick={() => dialog.current?.showModal()}><Layers size={17}/> Models</button>
    <span className={'status ' + (status === 'API online' ? 'online' : '')}>{status}</span>
    <dialog ref={dialog} aria-label="Model details">
      <button className="close" aria-label="Close" onClick={() => dialog.current?.close()}><X/></button>
      <h2>Model details</h2>
      {!info && <p>Model information requires a connection to the API.</p>}
      {info && Object.values(info).map(m => <section key={m.architecture}>
        <h3>{m.architecture}</h3>
        <p>{m.num_classes} classes · {m.image_size.join(' × ')} px · {m.parameters.toLocaleString('en')} parameters</p>
        <p>Validation accuracy · original {(100*m.metrics.orig_acc).toFixed(2)}% · modified {(100*m.metrics.aug_acc).toFixed(2)}%</p>
        <b>Combined macro-F1 {m.metrics.combined_f1.toFixed(4)}</b>
      </section>)}
    </dialog>
  </div></header>
}

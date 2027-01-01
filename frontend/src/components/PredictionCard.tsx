import type { Result, ModelMode } from '../types/api'
import TopPredictions from './TopPredictions'
import GradCamViewer from './GradCamViewer'

export default function PredictionCard({ result, mode, file, preview, cam }: {
  result: Result, mode: ModelMode, file: File, preview: string, cam: boolean
}) {
  const p = result.prediction
  return <section className="panel result">
    <div className="line"><b>{result.model}</b><small>{result.inference_time_ms.toFixed(1)} ms</small></div>
    <h2>{p.plant} · {p.disease}</h2>
    {cam && <GradCamViewer file={file} mode={mode} index={p.class_idx} preview={preview}/>}
    <TopPredictions predictions={result.top_k}/>
  </section>
}

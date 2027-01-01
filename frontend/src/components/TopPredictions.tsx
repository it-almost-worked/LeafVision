import type { Prediction } from '../types/api'

export default function TopPredictions({ predictions }: { predictions: Prediction[] }) {
  return <>
    <h3>Top predictions</h3>
    {predictions.map(p => <div key={p.class_idx}>
      <div className="line"><span>{p.plant} · {p.disease}</span>
        <b>{p.confidence > 0 && p.confidence < 0.0001 ? '<0.01' : (100*p.confidence).toFixed(2)}%</b>
      </div>
      <progress value={p.confidence} max={1}/>
    </div>)}
  </>
}

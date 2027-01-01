import type { Results } from '../types/api'
import PredictionCard from './PredictionCard'

export default function ModelComparison({ results, ...props }: {
  results: Results, file: File, preview: string, cam: boolean
}) {
  const { fast, accurate } = results
  return <>
    {fast && accurate && <p>Models predict {fast.prediction.class_idx === accurate.prediction.class_idx ? 'the same class' : 'different classes'}.</p>}
    <div className="grid results">
      {fast && <PredictionCard mode="fast" result={fast} {...props}/>}
      {accurate && <PredictionCard mode="accurate" result={accurate} {...props}/>}
    </div>
    <p>Confidence scores reflect model predictions. Confirm plant health with a specialist.</p>
  </>
}

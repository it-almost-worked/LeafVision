import { useEffect, useState } from 'react'
import { gradCam } from '../api/client'
import type { ModelMode } from '../types/api'

export default function GradCamViewer({ file, mode, index, preview }: {
  file: File, mode: ModelMode, index: number, preview: string
}) {
  const [url, setUrl] = useState('')
  const [original, setOriginal] = useState(false)
  const [error, setError] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    let src = ''
    gradCam(file, mode, index, controller.signal).then(blob => {
      if (!controller.signal.aborted) {
        src = URL.createObjectURL(blob)
        setUrl(src)
      }
    }).catch(() => { if (!controller.signal.aborted) setError(true) })
    return () => { controller.abort(); if (src) URL.revokeObjectURL(src) }
  }, [file, mode, index])
  if (!url) return <p role="status">{error ? 'Heatmap unavailable' : 'Generating heatmap…'}</p>
  return <div className="viewer">
    <img src={original ? preview : url} alt={original ? 'Original' : 'Grad-CAM for predicted class'}/>
    <button className="browse" onClick={() => setOriginal(!original)}>{original ? 'Show Grad-CAM' : 'Show original'}</button>
    <p>Warm colors highlight areas supporting this prediction.</p>
  </div>
}

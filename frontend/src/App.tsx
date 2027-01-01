import { useEffect, useRef, useState } from 'react'
import { analyze } from './api/client'
import Header from './components/Header'
import ImageUpload from './components/ImageUpload'
import ModelSelector from './components/ModelSelector'
import ModelComparison from './components/ModelComparison'
import type { AnalysisMode, Results } from './types/api'

export default function App() {
  const [mode, setMode] = useState<AnalysisMode>('accurate')
  const [cam, setCam] = useState(true)
  const [image, setImage] = useState<{ file: File, preview: string }>()
  const [results, setResults] = useState<Results>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const current = useRef<AbortController | null>(null)
  const output = useRef<HTMLDivElement>(null)

  useEffect(() => () => { if (image) URL.revokeObjectURL(image.preview) }, [image])
  useEffect(() => () => current.current?.abort(), [])
  useEffect(() => {
    if (results) output.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [results])

  function reset() {
    current.current?.abort()
    current.current = new AbortController()
    setBusy(false)
    setResults(undefined)
    setError('')
    return current.current.signal
  }

  async function choose(source?: File | string) {
    const signal = reset()
    setImage(undefined)
    if (!source) return
    let preview = ''
    try {
      let file: File
      if (typeof source === 'string') {
        const response = await fetch('/samples/' + source + '.jpg', { signal })
        if (!response.ok) throw new Error()
        file = new File([await response.blob()], source + '.jpg', { type: 'image/jpeg' })
      } else file = source
      if (signal.aborted) return
      if (!['image/jpeg','image/webp','image/png'].includes(file.type)) return setError('Choose a JPG, PNG or WebP image.')
      if (file.size > 10 * 1024 ** 2) return setError('Choose an image up to 10 MiB.')
      preview = URL.createObjectURL(file)
      const photo = new Image()
      photo.src = preview
      await photo.decode()
      if (signal.aborted) return
      if (photo.naturalWidth * photo.naturalHeight > 25000000) return setError('Choose an image up to 25 megapixels.')
      setImage({ file, preview })
      preview = ''
    } catch {
      if (!signal.aborted) setError('Could not open this photo. Try another image.')
    } finally {
      if (preview) URL.revokeObjectURL(preview)
    }
  }

  async function run() {
    if (!image) return
    const signal = reset()
    setBusy(true)
    try {
      const data = await analyze(image.file, mode, signal)
      if (!signal.aborted) setResults(data)
    } catch (e) {
      if (!signal.aborted) setError(e instanceof TypeError ? 'Cannot reach the API. Check the backend and try again.' : String(e))
    } finally {
      if (!signal.aborted) setBusy(false)
    }
  }

  return <>
    <Header/>
    <main className="wrap">
      <div className="intro">
        <h1>Leaf analysis</h1>
        <p>Upload a leaf photo to identify the plant and check for disease.</p>
      </div>
      <div className="grid">
        <ImageUpload preview={image?.preview || ''} onSelect={choose}/>
        <ModelSelector mode={mode} select={value => { reset(); setMode(value) }}
          ready={!!image} busy={busy} run={run} cam={cam} toggle={() => setCam(!cam)}/>
      </div>
      {error && <p role="alert">{error}</p>}
      <div ref={output} aria-live="polite">
        {image && results && <ModelComparison results={results} {...image} cam={cam}/>}
      </div>
      <footer>LeafVision · PlantVillage dataset</footer>
    </main>
  </>
}

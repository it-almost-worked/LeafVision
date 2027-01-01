import { useRef, useState } from 'react'
import { CloudUpload, X, Image as Photo } from 'lucide-react'

export default function ImageUpload({ preview, onSelect }: {
  preview: string, onSelect: (file?: File | string) => void
}) {
  const input = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  return <section className="panel upload">
    <h2><Photo/> Leaf image</h2>
    <input hidden ref={input} type="file" accept="image/png,image/jpeg,image/webp"
      onChange={e => {
        if (e.target.files?.length) onSelect(e.target.files[0])
        e.target.value = ''
      }}/>
    <div className="frame">
      <button className={'drop ' + (drag ? 'drag' : '')} onClick={() => input.current?.click()}
        onDragOver={e => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={e => { e.preventDefault(); setDrag(false); if (e.dataTransfer.files.length) onSelect(e.dataTransfer.files[0]) }}>
        {preview ? <img src={preview} alt="Selected leaf. Click to replace"/> : <>
          <i><CloudUpload size={32}/></i>
          <strong>Drop a leaf photo here</strong>
          <small>JPG, PNG or WebP · up to 10 MB</small>
          <span className="browse">Browse files</span>
        </>}
      </button>
      {preview && <button className="close" aria-label="Remove image" onClick={() => onSelect()}><X size={18}/></button>}
    </div>
    <div className="samples">Try a sample
      {['Apple', 'Tomato', 'Grape', 'Strawberry'].map(name =>
        <button key={name} title={name} onClick={() => onSelect(name)}>
          <img alt={name + ' sample'} src={'/samples/' + name + '.jpg'}/>
        </button>)}
    </div>
  </section>
}

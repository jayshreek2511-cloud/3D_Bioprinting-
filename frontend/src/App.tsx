import { useMemo, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import './App.css'

type Page = 'home' | 'analyze' | 'history' | 'model' | 'limitations'
type Quality = 'Good' | 'Under' | 'Over'

type Prediction = {
  predictedClass: Quality
  confidence: number
  probabilities: Record<Quality, number>
  referralRequired: boolean
  source: 'Demo' | 'API'
}

type HistoryItem = Prediction & {
  id: number
  fileName: string
  analyzedAt: string
}

const labels: Quality[] = ['Good', 'Under', 'Over']

const qualityCopy: Record<Quality, { title: string; body: string }> = {
  Good: {
    title: 'Nominal Good',
    body: 'The image is classified as a good extrusion pattern.',
  },
  Under: {
    title: 'Nominal Under',
    body: 'The image is classified as under-extrusion.',
  },
  Over: {
    title: 'Nominal Over',
    body: 'The image is classified as over-extrusion.',
  },
}

function Icon({ name }: { name: 'scan' | 'chart' | 'model' | 'info' | 'upload' | 'clock' }) {
  const paths = {
    scan: <><rect x="3" y="3" width="18" height="18" rx="4"/><path d="M7 12h10M12 7v10"/></>,
    chart: <><path d="M4 19V9M10 19V5M16 19v-7M22 19H2"/></>,
    model: <><path d="M12 2 3 7v10l9 5 9-5V7l-9-5Z"/><path d="m3 7 9 5 9-5M12 12v10"/></>,
    info: <><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7h.01"/></>,
    upload: <><path d="M12 16V4M7 9l5-5 5 5"/><path d="M5 20h14"/></>,
    clock: <><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></>,
  }
  return <svg viewBox="0 0 24 24" aria-hidden="true">{paths[name]}</svg>
}

function createDemoPrediction(fileName: string): Prediction {
  const seed = [...fileName].reduce((total, char) => total + char.charCodeAt(0), 0)
  const classIndex = seed % labels.length
  const predictedClass = labels[classIndex]
  const confidence = 0.72 + ((seed % 24) / 100)
  const remaining = 1 - confidence
  const probabilities: Record<Quality, number> = {
    Good: 0,
    Under: 0,
    Over: 0,
  }
  probabilities[predictedClass] = confidence
  labels.filter((label) => label !== predictedClass).forEach((label, index) => {
    probabilities[label] = index === 0 ? remaining * 0.72 : remaining * 0.28
  })

  return {
    predictedClass,
    confidence,
    probabilities,
    referralRequired: confidence < 0.78,
    source: 'Demo',
  }
}

function App() {
  const [page, setPage] = useState<Page>('home')
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const apiUrl = import.meta.env.VITE_API_URL as string | undefined

  const activeTitle = useMemo(() => {
    const titles: Record<Page, string> = {
      home: 'Overview',
      analyze: 'Analyze image',
      history: 'Analysis history',
      model: 'Model information',
      limitations: 'Limitations',
    }
    return titles[page]
  }, [page])

  function navigate(nextPage: Page) {
    setPage(nextPage)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  function validateAndSetFile(selectedFile: File) {
    setError('')
    setPrediction(null)
    if (!selectedFile.type.startsWith('image/')) {
      setError('Please choose a valid image file.')
      return
    }

    const url = URL.createObjectURL(selectedFile)
    const image = new Image()
    image.onload = () => {
      if (image.naturalWidth !== 224 || image.naturalHeight !== 224) {
        setError('The model requires a native 224 × 224 RGB image.')
        URL.revokeObjectURL(url)
        return
      }
      setFile(selectedFile)
      setPreview(url)
    }
    image.onerror = () => {
      setError('This image could not be opened.')
      URL.revokeObjectURL(url)
    }
    image.src = url
  }

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0]
    if (selected) validateAndSetFile(selected)
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setDragging(false)
    const selected = event.dataTransfer.files?.[0]
    if (selected) validateAndSetFile(selected)
  }

  async function analyze() {
    if (!file) return
    setIsAnalyzing(true)
    setError('')

    try {
      let result: Prediction
      if (apiUrl) {
        const formData = new FormData()
        formData.append('image', file)
        const response = await fetch(`${apiUrl.replace(/\/$/, '')}/predict`, {
          method: 'POST',
          body: formData,
        })
        if (!response.ok) {
          const body = await response.json().catch(() => null)
          throw new Error(body?.detail || `Inference failed (${response.status}).`)
        }
        const body = await response.json()
        result = {
          predictedClass: body.predicted_class,
          confidence: body.confidence,
          probabilities: body.probabilities,
          referralRequired: body.referral_required,
          source: 'API',
        }
      } else {
        await new Promise((resolve) => window.setTimeout(resolve, 850))
        result = createDemoPrediction(file.name)
      }

      setPrediction(result)
      setHistory((current) => [{
        ...result,
        id: Date.now(),
        fileName: file.name,
        analyzedAt: new Date().toLocaleString(),
      }, ...current].slice(0, 10))
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Analysis failed.')
    } finally {
      setIsAnalyzing(false)
    }
  }

  function resetAnalysis() {
    setFile(null)
    setPreview('')
    setPrediction(null)
    setError('')
    if (inputRef.current) inputRef.current.value = ''
  }

  const navItems: Array<{ page: Page; label: string; icon: 'scan' | 'chart' | 'model' | 'info' | 'clock' }> = [
    { page: 'home', label: 'Overview', icon: 'chart' },
    { page: 'analyze', label: 'Analyze', icon: 'scan' },
    { page: 'history', label: 'History', icon: 'clock' },
    { page: 'model', label: 'Model', icon: 'model' },
    { page: 'limitations', label: 'Limitations', icon: 'info' },
  ]

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button className="brand" onClick={() => navigate('home')} aria-label="Go to overview">
          <span className="brand-mark"><Icon name="scan" /></span>
          <span><strong>BioPrint</strong><small>Quality Assessment</small></span>
        </button>
        <nav aria-label="Primary navigation">
          {navItems.map((item) => (
            <button
              key={item.page}
              className={page === item.page ? 'nav-item active' : 'nav-item'}
              onClick={() => navigate(item.page)}
            >
              <Icon name={item.icon} />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-note">
          <span className="status-dot" />
          <div><strong>{apiUrl ? 'API connected' : 'Demo mode'}</strong><small>{apiUrl ? 'Live model endpoint' : 'Illustrative predictions'}</small></div>
        </div>
      </aside>

      <main>
        <header className="topbar">
          <div>
            <span className="eyebrow">Vision Transformer Research</span>
            <h1>{activeTitle}</h1>
          </div>
          <button className="primary-button compact" onClick={() => navigate('analyze')}>
            <Icon name="scan" /> Analyze image
          </button>
        </header>

        {page === 'home' && (
          <div className="page">
            <section className="hero-panel">
              <div className="hero-copy">
                <span className="pill">Nominal image classification</span>
                <h2>Screen underside extrusion images with a calibrated Swin-Tiny model.</h2>
                <p>Upload a native 224 × 224 RGB image to classify it as Good, Under, or Over. The interface displays class probabilities and a confidence referral flag.</p>
                <div className="hero-actions">
                  <button className="primary-button" onClick={() => navigate('analyze')}><Icon name="upload" /> Start analysis</button>
                  <button className="text-button" onClick={() => navigate('model')}>Explore the model →</button>
                </div>
              </div>
              <div className="hero-visual" aria-hidden="true">
                <div className="scan-frame"><span /><span /><span /><span /><i /></div>
                <div className="visual-label"><b>Good</b><small>Nominal class</small></div>
              </div>
            </section>

            <section className="metric-grid">
              <article><span>Official test accuracy</span><strong>95.375%</strong><small>122,380 images</small></article>
              <article><span>Macro F1</span><strong>95.240%</strong><small>Frozen seed-51 model</small></article>
              <article><span>Expected calibration error</span><strong>0.00523</strong><small>Temperature scaled</small></article>
              <article><span>Temperature</span><strong>1.2682</strong><small>Frozen calibration</small></article>
            </section>

            <section className="two-column">
              <article className="panel">
                <div className="panel-heading"><div><span className="eyebrow">Workflow</span><h3>How the classifier works</h3></div></div>
                <div className="workflow">
                  {['224 × 224 RGB image', 'ImageNet normalization', 'Swin-Tiny stages', 'Good / Under / Over'].map((step, index) => (
                    <div key={step}><span>{index + 1}</span><p>{step}</p></div>
                  ))}
                </div>
              </article>
              <article className="panel limitation-card">
                <div className="panel-heading"><div><span className="eyebrow">Important</span><h3>What this website does not do</h3></div></div>
                <p>This is a model-assisted screening interface—not a physical quality measurement, clinical validation, or closed-loop printer controller.</p>
                <button className="text-button" onClick={() => navigate('limitations')}>Read all limitations →</button>
              </article>
            </section>
          </div>
        )}

        {page === 'analyze' && (
          <div className="page analyze-layout">
            <section className="panel upload-panel">
              <div className="panel-heading">
                <div><span className="eyebrow">Input</span><h3>Upload an extrusion image</h3></div>
                <span className="badge">{apiUrl ? 'Live API' : 'Demo inference'}</span>
              </div>
              {!preview ? (
                <div
                  className={dragging ? 'dropzone dragging' : 'dropzone'}
                  onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={onDrop}
                  onClick={() => inputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') inputRef.current?.click() }}
                >
                  <span className="upload-icon"><Icon name="upload" /></span>
                  <strong>Drop your image here</strong>
                  <p>or click to browse</p>
                  <small>Native 224 × 224 RGB image · JPG or PNG</small>
                </div>
              ) : (
                <div className="preview-wrap">
                  <img src={preview} alt="Selected extrusion preview" />
                  <button className="remove-button" onClick={resetAnalysis}>Remove image</button>
                  <div className="preview-caption"><span>{file?.name}</span><small>224 × 224 pixels</small></div>
                </div>
              )}
              <input ref={inputRef} type="file" accept="image/jpeg,image/png" onChange={onFileChange} hidden />
              {error && <div className="error-message" role="alert">{error}</div>}
              <button className="primary-button full" disabled={!file || isAnalyzing} onClick={analyze}>
                {isAnalyzing ? 'Analyzing…' : 'Analyze image'}
              </button>
              <p className="privacy-note">The demo performs no upload. Live API mode sends the file to your configured endpoint.</p>
            </section>

            <section className="panel result-panel">
              <div className="panel-heading">
                <div><span className="eyebrow">Output</span><h3>Classification result</h3></div>
                {prediction && <span className="badge">{prediction.source}</span>}
              </div>
              {!prediction ? (
                <div className="empty-result">
                  <span><Icon name="scan" /></span>
                  <h4>Ready for analysis</h4>
                  <p>Upload a valid image and select Analyze image to view the predicted class and probabilities.</p>
                </div>
              ) : (
                <div className="result-content">
                  <div className={`prediction-card ${prediction.predictedClass.toLowerCase()}`}>
                    <span className="prediction-label">Predicted class</span>
                    <strong>{qualityCopy[prediction.predictedClass].title}</strong>
                    <p>{qualityCopy[prediction.predictedClass].body}</p>
                    <div className="confidence-row"><span>Confidence</span><strong>{(prediction.confidence * 100).toFixed(1)}%</strong></div>
                  </div>
                  <div className="probability-list">
                    <h4>Class probabilities</h4>
                    {labels.map((label) => (
                      <div className="probability-item" key={label}>
                        <div><span>{label}</span><strong>{(prediction.probabilities[label] * 100).toFixed(1)}%</strong></div>
                        <div className="bar"><i style={{ width: `${prediction.probabilities[label] * 100}%` }} /></div>
                      </div>
                    ))}
                  </div>
                  <div className={prediction.referralRequired ? 'referral warning' : 'referral'}>
                    <Icon name="info" />
                    <div><strong>{prediction.referralRequired ? 'Manual review recommended' : 'Confidence policy passed'}</strong><p>{prediction.referralRequired ? 'Confidence is below the configured referral threshold.' : 'The confidence threshold is passed for this demonstration.'}</p></div>
                  </div>
                </div>
              )}
            </section>
          </div>
        )}

        {page === 'history' && (
          <div className="page">
            <section className="panel history-panel">
              <div className="panel-heading"><div><span className="eyebrow">Session</span><h3>Recent analyses</h3></div><span className="badge">{history.length} records</span></div>
              {history.length === 0 ? (
                <div className="empty-result"><span><Icon name="clock" /></span><h4>No analyses yet</h4><p>Results from this browser session will appear here.</p></div>
              ) : (
                <div className="history-list">
                  {history.map((item) => (
                    <article key={item.id}>
                      <span className={`history-dot ${item.predictedClass.toLowerCase()}`} />
                      <div><strong>{item.fileName}</strong><small>{item.analyzedAt}</small></div>
                      <span className="history-result">{item.predictedClass}</span>
                      <strong>{(item.confidence * 100).toFixed(1)}%</strong>
                    </article>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}

        {page === 'model' && (
          <div className="page">
            <section className="model-hero panel">
              <span className="pill">Final frozen methodology</span>
              <h2>Swin-Tiny, seed 51</h2>
              <p>Standalone torchvision Swin-Tiny with a three-class output head. The official test model uses a frozen temperature of 1.26821397.</p>
            </section>
            <section className="metric-grid model-metrics">
              <article><span>Trainable parameters</span><strong>27.52M</strong><small>Three-class head</small></article>
              <article><span>Input size</span><strong>224²</strong><small>Native RGB image</small></article>
              <article><span>Classes</span><strong>3</strong><small>Good, Under, Over</small></article>
              <article><span>Test images</span><strong>122,380</strong><small>Frozen official test</small></article>
            </section>
            <section className="panel architecture-panel">
              <div className="panel-heading"><div><span className="eyebrow">Inference pipeline</span><h3>Image to probability</h3></div></div>
              <div className="pipeline">
                {['RGB conversion', 'Scale to [0,1]', 'ImageNet normalization', 'Swin-Tiny', 'Temperature softmax'].map((step, index) => (
                  <div key={step}><span>{index + 1}</span><strong>{step}</strong></div>
                ))}
              </div>
            </section>
          </div>
        )}

        {page === 'limitations' && (
          <div className="page">
            <section className="limitations-hero panel">
              <span className="pill caution">Use with care</span>
              <h2>Scope and unsupported claims</h2>
              <p>This project studies nominal image classification. It does not establish physical construct quality or printer control performance.</p>
            </section>
            <section className="limitations-grid">
              {[
                ['Nominal labels', 'Good, Under, and Over are nominal dataset labels—not direct measurements of physical material properties.'],
                ['No physical validation', 'The reported test does not independently validate printed construct quality in a physical manufacturing workflow.'],
                ['No closed-loop control', 'The interface does not command or adjust printer parameters. It is a screening and review tool.'],
                ['Limited generalization', 'Performance may change across printers, materials, lighting, cameras, and unseen printing conditions.'],
                ['Confidence is not certainty', 'Temperature scaling improves probability estimates, but confidence does not guarantee a correct label.'],
                ['Human review remains needed', 'Low-confidence cases should be referred for inspection rather than treated as automatically correct.'],
              ].map(([title, body]) => (
                <article className="panel" key={title}><span className="limit-number">!</span><h3>{title}</h3><p>{body}</p></article>
              ))}
            </section>
          </div>
        )}

        <footer>
          <span>Vision Transformers for Quality Assessment in 3D Bioprinting</span>
          <small>Model-assisted screening · Not a printer control system</small>
        </footer>
      </main>
    </div>
  )
}

export default App

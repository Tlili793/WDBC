import { useCallback, useEffect, useState } from 'react'

const FEATURE_GROUPS = [
  {
    title: 'Mean features',
    keys: [
      'radius1', 'texture1', 'perimeter1', 'area1', 'smoothness1',
      'compactness1', 'concavity1', 'concave_points1', 'symmetry1', 'fractal_dimension1',
    ],
  },
  {
    title: 'SE features',
    keys: [
      'radius2', 'texture2', 'perimeter2', 'area2', 'smoothness2',
      'compactness2', 'concavity2', 'concave_points2', 'symmetry2', 'fractal_dimension2',
    ],
  },
  {
    title: 'Worst features',
    keys: [
      'radius3', 'texture3', 'perimeter3', 'area3', 'smoothness3',
      'compactness3', 'concavity3', 'concave_points3', 'symmetry3', 'fractal_dimension3',
    ],
  },
]

const ALL_KEYS = FEATURE_GROUPS.flatMap((g) => g.keys)

const EMPTY = Object.fromEntries(ALL_KEYS.map((k) => [k, '']))

const SAMPLES = {
  malignant: {
    radius1: 17.99, texture1: 10.38, perimeter1: 122.8, area1: 1001.0, smoothness1: 0.1184,
    compactness1: 0.2776, concavity1: 0.3001, concave_points1: 0.1471, symmetry1: 0.2419, fractal_dimension1: 0.07871,
    radius2: 1.095, texture2: 0.9053, perimeter2: 8.589, area2: 153.4, smoothness2: 0.006399,
    compactness2: 0.04904, concavity2: 0.05373, concave_points2: 0.01587, symmetry2: 0.03003, fractal_dimension2: 0.006193,
    radius3: 25.38, texture3: 17.33, perimeter3: 184.6, area3: 2019.0, smoothness3: 0.1622,
    compactness3: 0.6656, concavity3: 0.7119, concave_points3: 0.2654, symmetry3: 0.4601, fractal_dimension3: 0.1189,
  },
  benign: {
    radius1: 13.54, texture1: 14.36, perimeter1: 87.46, area1: 566.3, smoothness1: 0.09779,
    compactness1: 0.08129, concavity1: 0.06664, concave_points1: 0.04781, symmetry1: 0.1885, fractal_dimension1: 0.05766,
    radius2: 0.2699, texture2: 0.7886, perimeter2: 2.058, area2: 23.56, smoothness2: 0.008462,
    compactness2: 0.0146, concavity2: 0.02387, concave_points2: 0.01315, symmetry2: 0.0198, fractal_dimension2: 0.0023,
    radius3: 15.11, texture3: 19.26, perimeter3: 99.7, area3: 711.2, smoothness3: 0.144,
    compactness3: 0.1773, concavity3: 0.239, concave_points3: 0.1288, symmetry3: 0.2977, fractal_dimension3: 0.07259,
  },
}

const TOUR_STEPS = [
  {
    target: 'guide',
    title: 'Usage guide',
    body: 'Click this ! button anytime to restart the interactive tour.',
  },
  {
    target: 'model',
    title: 'Choose a model',
    body: 'Pick any of the trained models. If omitted from the API request, ann_139 is used by default.',
  },
  {
    target: 'sample-malignant',
    title: 'Load sample data',
    body: 'Fill all 30 measurements with a malignant example. Use the benign button next to it for a benign example.',
  },
  {
    target: 'clear',
    title: 'Clear the form',
    body: 'Reset all 30 inputs, the result, and the explanation in one click.',
  },
  {
    target: 'features',
    title: 'Enter measurements',
    body: 'Provide the 30 WDBC nucleus features, grouped into Mean, SE, and Worst columns.',
  },
  {
    target: 'predict',
    title: 'Run prediction',
    body: 'Send the features and selected model to /predict. The response shows the class, malignant probability, and a SHAP explanation.',
  },
  {
    target: 'health',
    title: 'API status',
    body: 'Shows whether the FastAPI backend and its model are loaded and reachable.',
  },
  {
    target: 'mlflow',
    title: 'MLflow experiments',
    body: 'Open the MLflow experiments page in a new tab to inspect training runs and metrics.',
  },
]

const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
const MLFLOW_URL = import.meta.env.VITE_MLFLOW_URL || 'http://127.0.0.1:5000/#/experiments'

function toNumberMap(values) {
  const out = {}
  for (const key of ALL_KEYS) {
    const num = Number(values[key])
    if (values[key] === '' || Number.isNaN(num)) {
      throw new Error(`"${key}" must be a valid number`)
    }
    out[key] = num
  }
  return out
}

export default function App() {
  const [values, setValues] = useState(EMPTY)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [health, setHealth] = useState('checking')
  const [models, setModels] = useState(['ann_139'])
  const [modelName, setModelName] = useState('ann_139')
  const [tourStep, setTourStep] = useState(() => {
    try {
      return localStorage.getItem('wdbc_tour_seen') !== '1' ? 0 : null
    } catch {
      return 0
    }
  })
  const [tourRect, setTourRect] = useState(null)

  const closeTour = useCallback(() => {
    setTourStep(null)
    setTourRect(null)
    try {
      localStorage.setItem('wdbc_tour_seen', '1')
    } catch {}
  }, [])

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then((d) => setHealth(d.status === 'ok' ? 'online' : 'degraded'))
      .catch(() => setHealth('offline'))
    fetch(`${API_BASE}/models`)
      .then((r) => r.json())
      .then((d) => {
        const list = Array.isArray(d.models) && d.models.length ? d.models : ['ann_139']
        setModels(list)
        if (d.default && list.includes(d.default)) setModelName(d.default)
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (tourStep === null) return
    const step = TOUR_STEPS[tourStep]
    if (!step) return

    function measure() {
      const el = document.querySelector(`[data-tour="${step.target}"]`)
      if (!el) {
        setTourRect(null)
        return
      }
      const r = el.getBoundingClientRect()
      setTourRect({ top: r.top, left: r.left, width: r.width, height: r.height })
    }

    const target = document.querySelector(`[data-tour="${step.target}"]`)
    if (target) target.scrollIntoView({ block: 'nearest' })
    measure()
    window.addEventListener('resize', measure)
    window.addEventListener('scroll', measure, true)
    return () => {
      window.removeEventListener('resize', measure)
      window.removeEventListener('scroll', measure, true)
    }
  }, [tourStep])

  function goToStep(step) {
    setTourRect(null)
    setTourStep(step)
  }

  useEffect(() => {
    if (tourStep === null) return
    function onKeyDown(e) {
      if (e.key === 'Escape') {
        closeTour()
      } else if (e.key === 'ArrowRight') {
        if (tourStep === TOUR_STEPS.length - 1) closeTour()
        else goToStep(tourStep + 1)
      } else if (e.key === 'ArrowLeft') {
        goToStep(Math.max(0, tourStep - 1))
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [tourStep, closeTour])

  function nextTourStep() {
    if (tourStep >= TOUR_STEPS.length - 1) {
      closeTour()
    } else {
      goToStep(tourStep + 1)
    }
  }

  function handleChange(key, value) {
    setValues((prev) => ({ ...prev, [key]: value }))
  }

  function loadSample(name) {
    const sample = SAMPLES[name]
    setValues(Object.fromEntries(ALL_KEYS.map((k) => [k, String(sample[k])])))
    setResult(null)
    setError('')
  }

  function clearForm() {
    setValues(EMPTY)
    setResult(null)
    setError('')
  }

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    setResult(null)
    setLoading(true)
    try {
      const features = toNumberMap(values)
      const response = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features, model_name: modelName }),
      })
      const data = await response.json()
      if (!response.ok) {
        const detail = typeof data.detail === 'string'
          ? data.detail
          : JSON.stringify(data.detail || data)
        throw new Error(detail)
      }
      setResult(data)
    } catch (err) {
      setError(err.message || 'Prediction failed')
    } finally {
      setLoading(false)
    }
  }

  const currentStep = tourStep !== null ? TOUR_STEPS[tourStep] : null
  let cardPos = null
  if (currentStep && tourRect) {
    const cardWidth = Math.min(340, window.innerWidth - 24)
    const estimatedCardHeight = 220
    const placeBelow = tourRect.bottom + estimatedCardHeight + 28 < window.innerHeight
    const top = placeBelow
      ? tourRect.bottom + 16
      : Math.max(12, tourRect.top - estimatedCardHeight - 16)
    const left = Math.max(
      12,
      Math.min(
        window.innerWidth - cardWidth - 12,
        tourRect.left + tourRect.width / 2 - cardWidth / 2,
      ),
    )
    const arrowLeft = Math.max(
      20,
      Math.min(
        cardWidth - 20,
        tourRect.left + tourRect.width / 2 - left,
      ),
    )
    cardPos = { top, left, width: cardWidth, placeBelow, arrowLeft }
  }

  return (
    <div className="app">
      <header className="header">
        <div>
          <p className="eyebrow">WDBC / ANN-139</p>
          <h1>Breast Cancer Prediction</h1>
          <p className="subtitle">Enter the 30 nucleus measurements to get a model prediction.</p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="guide-btn"
            data-tour="guide"
            aria-label="Usage guide"
            title="Usage guide"
            onClick={() => goToStep(0)}
          >
            !
          </button>
          <div className={`health health-${health}`} data-tour="health">
            <span className="dot" />
            API {health}
          </div>
          <a className="btn secondary" data-tour="mlflow" href={MLFLOW_URL} target="_blank" rel="noopener noreferrer">
            MLflow
          </a>
        </div>
      </header>

      <div className="actions">
        <label className="model-select" data-tour="model">
          <span className="muted">Model</span>
          <select value={modelName} onChange={(e) => setModelName(e.target.value)}>
            {models.map((name) => (
              <option key={name} value={name}>{name}</option>
            ))}
          </select>
        </label>
        <button type="button" className="btn secondary" data-tour="sample-malignant" onClick={() => loadSample('malignant')}>Load malignant sample</button>
        <button type="button" className="btn secondary" onClick={() => loadSample('benign')}>Load benign sample</button>
        <button type="button" className="btn ghost" data-tour="clear" onClick={clearForm}>Clear</button>
      </div>

      <form onSubmit={handleSubmit} className="form">
        <div className="groups">
          {FEATURE_GROUPS.map((group, index) => (
            <section
              className="group"
              key={group.title}
              data-tour={index === 0 ? 'features' : undefined}
            >
              <h2>{group.title}</h2>
              <div className="fields">
                {group.keys.map((key) => (
                  <label className="field" key={key}>
                    <span>{key}</span>
                    <input
                      type="number"
                      step="any"
                      required
                      value={values[key]}
                      onChange={(e) => handleChange(key, e.target.value)}
                      placeholder="0.0"
                    />
                  </label>
                ))}
              </div>
            </section>
          ))}
        </div>

        <div className="submit-row">
          <button type="submit" className="btn primary" data-tour="predict" disabled={loading}>
            {loading ? 'Predicting...' : 'Predict'}
          </button>
        </div>
      </form>

      {error && <div className="panel error">Error: {error}</div>}

      {result && (
        <div className={`panel result ${result.label === 'Malignant' ? 'malignant' : 'benign'}`}>
          <p className="result-label">Prediction</p>
          <p className="result-value">{result.label}</p>
          <div className="result-details">
            <div><span className="muted">Model</span><strong>{result.model_name}</strong></div>
            <div><span className="muted">Class</span><strong>{result.prediction} ({result.label})</strong></div>
            <div><span className="muted">Malignant probability</span><strong>{(result.malignant_probability * 100).toFixed(4)}%</strong></div>
          </div>
        </div>
      )}

      {result?.explanation && (
        <section className="panel explanation">
          <div className="explanation-header">
            <div>
              <p className="result-label">Explanation (SHAP)</p>
              <p className="subtitle">Top features pushing the prediction toward malignant or benign.</p>
            </div>
            <div className="baseline">
              <span className="muted">Baseline malignant probability</span>
              <strong>{(result.explanation.base_value * 100).toFixed(2)}%</strong>
              <span className="muted">→ {(result.malignant_probability * 100).toFixed(2)}%</span>
            </div>
          </div>
          <div className="shap-list">
            {(() => {
              const maxAbs = Math.max(
                ...result.explanation.contributions.map((c) => Math.abs(c.shap_value)),
                1e-9,
              )
              return result.explanation.contributions.map((c) => {
                const pct = c.shap_value * 100
                const positive = pct >= 0
                return (
                  <div className="shap-row" key={c.feature}>
                    <div className="shap-meta">
                      <span className="shap-feature">{c.feature}</span>
                      <span className="muted">value: {c.value}</span>
                      <span className={`shap-delta ${positive ? 'positive' : 'negative'}`}>
                        {positive ? '+' : ''}{pct.toFixed(2)}%
                      </span>
                    </div>
                    <div className="shap-track">
                      <div
                        className={`shap-bar ${positive ? 'positive' : 'negative'}`}
                        style={{ width: `${(Math.abs(c.shap_value) / maxAbs) * 100}%` }}
                      />
                    </div>
                  </div>
                )
              })
            })()}
          </div>
          <div className="shap-legend">
            <span><i className="swatch positive" /> pushes toward Malignant</span>
            <span><i className="swatch negative" /> pushes toward Benign</span>
          </div>
        </section>
      )}

      {currentStep && tourRect && (
        <>
          <div
            className="tour-highlight"
            style={{
              top: tourRect.top - 4,
              left: tourRect.left - 4,
              width: tourRect.width + 8,
              height: tourRect.height + 8,
            }}
          />
          {cardPos && (
            <div
              className="tour-card"
              role="dialog"
              aria-modal="true"
              aria-labelledby="tour-title"
              style={{ top: cardPos.top, left: cardPos.left, width: cardPos.width }}
            >
              <div
                className={`tour-arrow ${cardPos.placeBelow ? 'up' : 'down'}`}
                style={{ left: cardPos.arrowLeft }}
              />
              <p className="eyebrow">Step {tourStep + 1} / {TOUR_STEPS.length}</p>
              <h2 id="tour-title">{currentStep.title}</h2>
              <p className="tour-body">{currentStep.body}</p>
              <div className="tour-actions">
                <button
                  type="button"
                  className="btn ghost"
                  disabled={tourStep === 0}
                  onClick={() => goToStep(tourStep - 1)}
                >
                  Back
                </button>
                <button type="button" className="btn ghost" onClick={closeTour}>Skip</button>
                <button type="button" className="btn primary" onClick={nextTourStep}>
                  {tourStep === TOUR_STEPS.length - 1 ? 'Finish' : 'Next'}
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}

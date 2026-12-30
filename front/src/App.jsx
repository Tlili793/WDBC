import { useEffect, useState } from 'react'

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
  const [showGuide, setShowGuide] = useState(() => {
    try {
      return localStorage.getItem('wdbc_guide_seen') !== '1'
    } catch {
      return true
    }
  })

  function closeGuide() {
    setShowGuide(false)
    try {
      localStorage.setItem('wdbc_guide_seen', '1')
    } catch {}
  }

  useEffect(() => {
    if (!showGuide) return
    function onKeyDown(e) {
      if (e.key === 'Escape') closeGuide()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [showGuide])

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
            aria-label="Usage guide"
            title="Usage guide"
            onClick={() => setShowGuide(true)}
          >
            !
          </button>
          <div className={`health health-${health}`}>
            <span className="dot" />
            API {health}
          </div>
          <a className="btn secondary" href={MLFLOW_URL} target="_blank" rel="noopener noreferrer">
            MLflow
          </a>
        </div>
      </header>

      <div className="actions">
        <label className="model-select">
          <span className="muted">Model</span>
          <select value={modelName} onChange={(e) => setModelName(e.target.value)}>
            {models.map((name) => (
              <option key={name} value={name}>{name}</option>
            ))}
          </select>
        </label>
        <button type="button" className="btn secondary" onClick={() => loadSample('malignant')}>Load malignant sample</button>
        <button type="button" className="btn secondary" onClick={() => loadSample('benign')}>Load benign sample</button>
        <button type="button" className="btn ghost" onClick={clearForm}>Clear</button>
      </div>

      <form onSubmit={handleSubmit} className="form">
        <div className="groups">
          {FEATURE_GROUPS.map((group) => (
            <section className="group" key={group.title}>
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
          <button type="submit" className="btn primary" disabled={loading}>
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

      {showGuide && (
        <div className="modal-backdrop" onClick={closeGuide}>
          <div
            className="modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="guide-title"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <div>
                <p className="eyebrow">Quick start</p>
                <h2 id="guide-title">Usage guide</h2>
              </div>
              <button type="button" className="modal-close" aria-label="Close guide" onClick={closeGuide}>
                ×
              </button>
            </div>
            <ol className="guide-steps">
              <li>
                <strong>Choose a model.</strong> The dropdown selects among the available trained models;
                <code>ann_139</code> is the default.
              </li>
              <li>
                <strong>Provide the 30 measurements.</strong> Fields are grouped by Mean, SE, and Worst
                nucleus features. Use <em>Load malignant sample</em> or <em>Load benign sample</em> to try it instantly.
              </li>
              <li>
                <strong>Predict.</strong> The result shows the class (<code>0 = Benign</code>, <code>1 = Malignant</code>)
                and the malignant probability.
              </li>
              <li>
                <strong>Read the SHAP explanation.</strong> Top 10 features explain the shift from baseline to
                final probability: red (+) pushes toward Malignant, green (−) toward Benign.
              </li>
              <li>
                <strong>Header controls.</strong> The status badge shows API health, <em>MLflow</em> opens the
                experiment tracker, and <code>!</code> reopens this guide.
              </li>
            </ol>
            <div className="modal-actions">
              <button type="button" className="btn primary" onClick={closeGuide}>Got it</button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

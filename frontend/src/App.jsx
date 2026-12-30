import React, { useEffect, useRef, useState } from 'react';
import { fetchLatestOutput, generateSlideshow } from './api.js';
import PipelineStatus from './components/PipelineStatus.jsx';
import ResultView from './components/ResultView.jsx';

const MIN_CHARS = 50;

export default function App() {
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [hasPrevious, setHasPrevious] = useState(false);
  const [submittedText, setSubmittedText] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const resultAnchorRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    let active = true;
    fetchLatestOutput()
      .then((latest) => {
        if (active && latest?.has_output) setHasPrevious(true);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (loading || result || error) {
      resultAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [loading, result, error]);

  const trimmedLength = input.trim().replace(/\s+/g, ' ').length;
  const isReadyToCreate = !loading && trimmedLength >= MIN_CHARS;

  let helperText = 'Paste an article, note, or short story to begin.';
  if (trimmedLength > 0 && trimmedLength < MIN_CHARS) {
    helperText = 'Add a couple more sentences so we have enough to build your story.';
  } else if (trimmedLength >= MIN_CHARS) {
    helperText = 'Looks good — ready when you are.';
  }

  async function handleCreate(event) {
    event.preventDefault();
    const text = input.trim();
    if (!text || loading || trimmedLength < MIN_CHARS) return;

    setError('');
    setResult(null);
    setSubmittedText(text);
    setLoading(true);

    try {
      const data = await generateSlideshow(text);
      setResult(data);
      setHasPrevious(true);
      setInput('');
    } catch (err) {
      setError(
        err.message || 'Something went wrong while creating your video. Please try again.'
      );
    } finally {
      setLoading(false);
    }
  }

  async function handleViewLast() {
    if (loading) return;
    setError('');
    try {
      const latest = await fetchLatestOutput();
      if (latest?.has_output) {
        setSubmittedText('');
        setResult(latest);
      }
    } catch {
      setError('Could not load your previous video right now.');
    }
  }

  function handleStartOver() {
    if (loading) return;
    setInput('');
    setSubmittedText('');
    setResult(null);
    setError('');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  return (
    <div className="page">
      <div className="ambient-glow" aria-hidden="true" />

      <header className="site-header">
        <button type="button" className="brand-mark" onClick={handleStartOver}>
          <span className="brand-dot" aria-hidden="true" />
          <span className="brand-name">AutoGen-Studio</span>
        </button>

        <nav className="header-nav">
          {hasPrevious && !loading && (
            <button type="button" className="nav-link" onClick={handleViewLast}>
              Last video
            </button>
          )}
          {(result || error || submittedText) && !loading && (
            <button type="button" className="nav-link" onClick={handleStartOver}>
              Start over
            </button>
          )}
        </nav>
      </header>

      <main className="studio-main">
        <section className={`hero ${result || loading ? 'compact' : ''}`}>
          <h1 className="hero-title">AutoGen-Studio</h1>
          <p className="hero-subtitle">
            Turn any article, note, or story into a narrated video with custom visuals
            and Hindi voiceover.
          </p>
        </section>

        <section className="composer-card animate-rise">
          <form onSubmit={handleCreate}>
            <label htmlFor="story-input" className="sr-only">
              Paste your text here
            </label>
            <textarea
              ref={textareaRef}
              id="story-input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Paste your article, notes, or story here…"
              rows={result || loading ? 4 : 6}
              disabled={loading}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && isReadyToCreate) {
                  handleCreate(e);
                }
              }}
            />
            <div className="composer-bar">
              <div className="composer-left">
                <span className="helper-note">{helperText}</span>
              </div>
              <button type="submit" className="primary-btn" disabled={!isReadyToCreate}>
                <span>{loading ? 'Creating…' : 'Create Video'}</span>
                {!loading && (
                  <span className="btn-arrow" aria-hidden="true">
                    →
                  </span>
                )}
              </button>
            </div>
          </form>
        </section>

        <div ref={resultAnchorRef} className="output-anchor">
          {submittedText && (loading || result) && (
            <div className="submitted-preview animate-rise">
              <span className="submitted-label">Your text</span>
              <p>
                {submittedText.length > 260
                  ? `${submittedText.slice(0, 260)}…`
                  : submittedText}
              </p>
            </div>
          )}

          {loading && <PipelineStatus />}

          {error && (
            <div className="notice-card animate-rise" role="alert">
              <strong>Couldn’t finish your video</strong>
              <p>{error}</p>
            </div>
          )}

          {result && !loading && <ResultView result={result} />}
        </div>
      </main>
    </div>
  );
}

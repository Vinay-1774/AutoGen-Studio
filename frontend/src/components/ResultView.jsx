import React, { useState } from 'react';

export default function ResultView({ result }) {
  const [activeScriptTab, setActiveScriptTab] = useState('english');
  const [captionsOpen, setCaptionsOpen] = useState(false);

  if (!result) return null;

  const {
    narration_script: narrationScript,
    hindi_script: hindiScript,
    scenes = [],
    generated_images: images = [],
    generated_audio: audioUrl,
    generated_video: videoUrl,
    subtitles = [],
    subtitles_srt_url: srtUrl,
  } = result;

  const visualMoments =
    scenes.length > 0
      ? scenes.map((scene, idx) => ({
          key: `scene-${scene.scene_number || idx + 1}`,
          number: scene.scene_number || idx + 1,
          title: scene.scene_title || `Scene ${idx + 1}`,
          description: scene.description || '',
          imageUrl: scene.image_url || images[idx] || null,
        }))
      : images.map((url, idx) => ({
          key: `img-${idx + 1}`,
          number: idx + 1,
          title: `Scene ${idx + 1}`,
          description: '',
          imageUrl: url,
        }));

  let lastSceneNum = null;

  return (
    <div className="result-flow">
      {videoUrl && (
        <section className="surface-card video-card animate-rise">
          <div className="section-head">
            <div>
              <h3>Your Video</h3>
              <p className="section-note">Ready to watch and share</p>
            </div>
            <a className="soft-btn" href={videoUrl} download="autogen-studio-video.mp4">
              Save Video
            </a>
          </div>
          <div className="video-wrap">
            <video key={videoUrl} src={videoUrl} controls preload="metadata" />
          </div>
        </section>
      )}

      {visualMoments.length > 0 && (
        <section className="surface-card animate-rise delay-1">
          <div className="section-head">
            <div>
              <h3>Visual Scenes</h3>
              <p className="section-note">{visualMoments.length} illustrated moments</p>
            </div>
          </div>
          <div className="moments-grid">
            {visualMoments.map((moment, idx) => (
              <figure
                className="moment-card"
                key={moment.key}
                style={{ animationDelay: `${idx * 70}ms` }}
              >
                <div className="moment-media">
                  {moment.imageUrl ? (
                    <img
                      src={moment.imageUrl}
                      alt={`Part ${moment.number}: ${moment.title}`}
                      loading="lazy"
                    />
                  ) : (
                    <div className="moment-empty">Visual unavailable</div>
                  )}
                  <span className="moment-number">{moment.number}</span>
                </div>
                <figcaption>
                  <div className="moment-title">{moment.title}</div>
                  {moment.description && <p className="moment-desc">{moment.description}</p>}
                </figcaption>
              </figure>
            ))}
          </div>
        </section>
      )}

      {audioUrl && (
        <section className="surface-card animate-rise delay-2">
          <div className="section-head">
            <div>
              <h3>Hindi Voiceover</h3>
              <p className="section-note">Listen to the narration on its own</p>
            </div>
            <a className="soft-btn" href={audioUrl} download="autogen-studio-voiceover.mp3">
              Save Audio
            </a>
          </div>
          <audio key={audioUrl} className="audio-bar" src={audioUrl} controls preload="metadata" />
        </section>
      )}

      {(narrationScript || hindiScript) && (
        <section className="surface-card animate-rise delay-2">
          <div className="section-head">
            <div>
              <h3>Story Script</h3>
              <p className="section-note">Read through what is spoken in the video</p>
            </div>
            {narrationScript && hindiScript && (
              <div className="segmented" role="tablist" aria-label="Script language">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeScriptTab === 'english'}
                  className={activeScriptTab === 'english' ? 'seg-btn active' : 'seg-btn'}
                  onClick={() => setActiveScriptTab('english')}
                >
                  English
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeScriptTab === 'hindi'}
                  className={activeScriptTab === 'hindi' ? 'seg-btn active' : 'seg-btn'}
                  onClick={() => setActiveScriptTab('hindi')}
                >
                  Hindi
                </button>
              </div>
            )}
          </div>
          <p className={activeScriptTab === 'hindi' ? 'story-text hindi-font' : 'story-text'}>
            {activeScriptTab === 'hindi'
              ? hindiScript || narrationScript
              : narrationScript || hindiScript}
          </p>
        </section>
      )}

      {(subtitles.length > 0 || srtUrl) && (
        <section className="surface-card animate-rise delay-3">
          <div className="section-head">
            <div>
              <h3>Captions & Timing</h3>
              <p className="section-note">Line-by-line Hindi captions synced to the voice</p>
            </div>
            <div className="head-actions">
              {srtUrl && (
                <a className="soft-btn" href={srtUrl} download="autogen-studio-captions.srt">
                  Save Captions
                </a>
              )}
              {subtitles.length > 0 && (
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={() => setCaptionsOpen((open) => !open)}
                >
                  {captionsOpen ? 'Hide lines' : 'Show lines'}
                </button>
              )}
            </div>
          </div>

          {captionsOpen && subtitles.length > 0 && (
            <div className="captions-scroll hindi-font">
              {subtitles.map((sub, idx) => {
                const isNewScene = sub.scene_number && sub.scene_number !== lastSceneNum;
                if (isNewScene) lastSceneNum = sub.scene_number;
                return (
                  <div key={sub.index || idx} className="caption-group">
                    {isNewScene && (
                      <div className="caption-heading">
                        Part {sub.scene_number}
                        {sub.scene_title ? ` · ${sub.scene_title}` : ''}
                      </div>
                    )}
                    <div className="caption-line">
                      <span className="caption-time">{sub.start_time}</span>
                      <span>{sub.text}</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}
    </div>
  );
}

import React, { useEffect, useState } from 'react';

const JOURNEY_STEPS = [
  { label: 'Reading your text', detail: 'Understanding the main ideas' },
  { label: 'Writing the story', detail: 'Shaping it into smooth narration' },
  { label: 'Planning each scene', detail: 'Breaking the story into moments' },
  { label: 'Creating visuals', detail: 'Illustrating every part of the story' },
  { label: 'Translating to Hindi', detail: 'Making the voice sound natural' },
  { label: 'Recording voiceover', detail: 'Bringing the story to life' },
  { label: 'Syncing captions', detail: 'Matching words with the voice' },
  { label: 'Finishing your video', detail: 'Putting everything together' },
];

export default function PipelineStatus() {
  const [activeIndex, setActiveIndex] = useState(0);

  useEffect(() => {
    const interval = setInterval(() => {
      setActiveIndex((prev) => (prev < JOURNEY_STEPS.length - 1 ? prev + 1 : prev));
    }, 5200);
    return () => clearInterval(interval);
  }, []);

  const currentStep = JOURNEY_STEPS[activeIndex];
  const progressPercent = Math.round(((activeIndex + 1) / JOURNEY_STEPS.length) * 100);

  return (
    <div className="progress-card animate-rise" role="status" aria-live="polite">
      <div className="progress-top">
        <div className="pulse-ring" aria-hidden="true">
          <span className="pulse-dot" />
        </div>
        <div>
          <h3>{currentStep.label}…</h3>
          <p>{currentStep.detail}</p>
        </div>
        <span className="progress-counter">
          {activeIndex + 1} of {JOURNEY_STEPS.length}
        </span>
      </div>

      <div className="progress-track" aria-hidden="true">
        <div className="progress-fill" style={{ width: `${progressPercent}%` }} />
      </div>

      <div className="progress-list">
        {JOURNEY_STEPS.map((step, index) => {
          const state =
            index < activeIndex ? 'done' : index === activeIndex ? 'active' : 'upcoming';
          return (
            <div className={`progress-item ${state}`} key={step.label}>
              <span className="progress-marker" aria-hidden="true">
                {state === 'done' ? '✓' : ''}
              </span>
              <span>{step.label}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

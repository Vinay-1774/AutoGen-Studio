const API_BASE = import.meta.env.VITE_API_BASE_URL || '';

function resolveUrl(path) {
  if (!path) return null;
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  return `${API_BASE}${path}`;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/api/health`);
  if (!response.ok) throw new Error('Backend unreachable');
  return response.json();
}

export async function fetchLatestOutput() {
  const response = await fetch(`${API_BASE}/api/latest`);
  if (!response.ok) throw new Error('Failed to load latest output');
  const data = await response.json();
  return {
    ...data,
    generated_video: resolveUrl(data.generated_video),
    generated_audio: resolveUrl(data.generated_audio),
    subtitles_srt_url: resolveUrl(data.subtitles_srt_url),
    generated_images: (data.generated_images || []).map(resolveUrl),
  };
}

export async function generateSlideshow(content) {
  const response = await fetch(`${API_BASE}/api/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content }),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok || data.status === 'failed' || data.error_message) {
    throw new Error(data.error_message || `Request failed (${response.status})`);
  }

  return {
    ...data,
    generated_video: resolveUrl(data.generated_video),
    generated_audio: resolveUrl(data.generated_audio),
    subtitles_srt_url: resolveUrl(data.subtitles_srt_url),
    generated_images: (data.generated_images || []).map(resolveUrl),
    scenes: (data.scenes || []).map((scene) => ({
      ...scene,
      image_url: resolveUrl(scene.image_url),
    })),
  };
}

export interface FrontendEnvConfig {
  apiBaseUrl: string;
  appName: string;
  requestTimeoutMs: number;
}

export function getEnvConfig(): FrontendEnvConfig {
  const rawBaseUrl = import.meta.env.VITE_API_BASE_URL;
  const apiBaseUrl = typeof rawBaseUrl === 'string' ? rawBaseUrl.trim().replace(/\/+$/, '') : '';
  const rawName = import.meta.env.VITE_APP_NAME;
  const appName = typeof rawName === 'string' && rawName.trim() ? rawName.trim() : 'AutoOps AI';
  const rawTimeout = Number(import.meta.env.VITE_REQUEST_TIMEOUT_MS);
  const requestTimeoutMs = Number.isFinite(rawTimeout) && rawTimeout > 0 ? rawTimeout : 15000;

  return {
    apiBaseUrl,
    appName,
    requestTimeoutMs,
  };
}

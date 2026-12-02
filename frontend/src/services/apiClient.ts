import axios, { AxiosError, AxiosInstance, InternalAxiosRequestConfig } from 'axios';
import type { ApiErrorEnvelope } from '@/types/api';
import type { TokenPairResponse } from '@/types/auth';
import { getEnvConfig } from '@/utils/env';
import { tokenStore } from './tokenStore';

export class ApiClientError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly requestId?: string | null;
  public readonly details?: unknown;

  constructor(
    message: string,
    status: number,
    code = 'API_ERROR',
    requestId?: string | null,
    details?: unknown,
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }
}

interface RetryableRequestConfig extends InternalAxiosRequestConfig {
  _retry?: boolean;
}

type SessionExpiredListener = () => void;

let sessionExpiredListener: SessionExpiredListener | null = null;
let refreshPromise: Promise<string | null> | null = null;

export function setSessionExpiredListener(listener: SessionExpiredListener | null): void {
  sessionExpiredListener = listener;
}

function generateRequestId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `fe_${crypto.randomUUID().slice(0, 12)}`;
  }
  return `fe_${Date.now().toString(36)}`;
}

export function normalizeApiError(error: unknown): ApiClientError {
  if (error instanceof ApiClientError) {
    return error;
  }

  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<ApiErrorEnvelope>;
    const status = axiosErr.response?.status ?? 0;
    const envelope = axiosErr.response?.data;

    if (envelope && typeof envelope === 'object' && 'error' in envelope && envelope.error) {
      return new ApiClientError(
        envelope.error.message || 'Request failed.',
        status,
        envelope.error.code || `HTTP_${status}`,
        envelope.error.request_id,
        envelope.error.details,
      );
    }

    if (axiosErr.code === 'ECONNABORTED') {
      return new ApiClientError('Request timed out. Please try again.', 408, 'REQUEST_TIMEOUT');
    }

    if (!axiosErr.response) {
      return new ApiClientError(
        'Unable to reach the AutoOps backend service.',
        0,
        'NETWORK_ERROR',
      );
    }

    return new ApiClientError(
      axiosErr.message || 'An unexpected API error occurred.',
      status,
      `HTTP_${status}`,
    );
  }

  if (error instanceof Error) {
    return new ApiClientError(error.message, 0, 'UNKNOWN_ERROR');
  }

  return new ApiClientError('An unknown error occurred.', 0, 'UNKNOWN_ERROR');
}

export function createApiClient(): AxiosInstance {
  const env = getEnvConfig();

  const client = axios.create({
    baseURL: env.apiBaseUrl,
    timeout: env.requestTimeoutMs,
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
  });

  client.interceptors.request.use((config: InternalAxiosRequestConfig) => {
    const token = tokenStore.getAccessToken();
    if (token) {
      config.headers.set('Authorization', `Bearer ${token}`);
    }
    if (!config.headers.has('X-Request-ID')) {
      config.headers.set('X-Request-ID', generateRequestId());
    }
    return config;
  });

  client.interceptors.response.use(
    (response) => response,
    async (error: unknown) => {
      if (!axios.isAxiosError(error) || !error.config) {
        return Promise.reject(normalizeApiError(error));
      }

      const originalRequest = error.config as RetryableRequestConfig;
      const status = error.response?.status;
      const url = originalRequest.url ?? '';
      const isAuthEndpoint =
        url.includes('/api/v1/auth/login') ||
        url.includes('/api/v1/auth/register') ||
        url.includes('/api/v1/auth/refresh');

      if (status === 401 && !originalRequest._retry && !isAuthEndpoint) {
        const currentRefreshToken = tokenStore.getRefreshToken();
        if (!currentRefreshToken) {
          tokenStore.clear();
          sessionExpiredListener?.();
          return Promise.reject(normalizeApiError(error));
        }

        originalRequest._retry = true;

        try {
          if (!refreshPromise) {
            refreshPromise = client
              .post<TokenPairResponse>('/api/v1/auth/refresh', {
                refresh_token: currentRefreshToken,
              })
              .then((res) => {
                tokenStore.setTokens(res.data.access_token, res.data.refresh_token);
                return res.data.access_token;
              })
              .catch(() => {
                tokenStore.clear();
                sessionExpiredListener?.();
                return null;
              })
              .finally(() => {
                refreshPromise = null;
              });
          }

          const newAccessToken = await refreshPromise;
          if (newAccessToken) {
            originalRequest.headers.set('Authorization', `Bearer ${newAccessToken}`);
            return client(originalRequest);
          }
        } catch {
          tokenStore.clear();
          sessionExpiredListener?.();
        }
      }

      return Promise.reject(normalizeApiError(error));
    },
  );

  return client;
}

export const apiClient = createApiClient();

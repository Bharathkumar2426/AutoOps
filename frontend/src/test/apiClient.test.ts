import { AxiosError, AxiosHeaders } from 'axios';
import { describe, expect, it } from 'vitest';
import { ApiClientError, createApiClient, normalizeApiError } from '@/services/apiClient';
import { tokenStore } from '@/services/tokenStore';

describe('apiClient and tokenStore', () => {
  it('stores tokens in memory only and never writes to localStorage', () => {
    if (typeof window.localStorage?.clear === 'function') {
      window.localStorage.clear();
    }
    tokenStore.setTokens('acc_123', 'ref_456');

    expect(tokenStore.getAccessToken()).toBe('acc_123');
    expect(tokenStore.getRefreshToken()).toBe('ref_456');
    if (window.localStorage) {
      expect(window.localStorage.length).toBe(0);
    }

    tokenStore.clear();
    expect(tokenStore.getAccessToken()).toBeNull();
    expect(tokenStore.getRefreshToken()).toBeNull();
  });

  it('configures Axios instance with timeout and JSON headers', () => {
    const client = createApiClient();
    expect(client.defaults.timeout).toBeGreaterThan(0);
    expect(client.defaults.headers['Content-Type']).toBe('application/json');
  });

  it('normalizes backend ErrorResponse envelopes cleanly', () => {
    const axiosError = new AxiosError(
      'Request failed with status code 401',
      'ERR_BAD_REQUEST',
      undefined,
      undefined,
      {
        status: 401,
        statusText: 'Unauthorized',
        headers: new AxiosHeaders(),
        config: { headers: new AxiosHeaders() },
        data: {
          error: {
            code: 'UNAUTHORIZED',
            message: 'Invalid email or password.',
            request_id: 'req_abc123',
            timestamp: 1700000000,
          },
        },
      },
    );

    const normalized = normalizeApiError(axiosError);
    expect(normalized).toBeInstanceOf(ApiClientError);
    expect(normalized.status).toBe(401);
    expect(normalized.code).toBe('UNAUTHORIZED');
    expect(normalized.message).toBe('Invalid email or password.');
    expect(normalized.requestId).toBe('req_abc123');
  });

  it('normalizes timeout errors cleanly', () => {
    const timeoutError = new AxiosError('timeout of 15000ms exceeded', 'ECONNABORTED');
    const normalized = normalizeApiError(timeoutError);
    expect(normalized.code).toBe('REQUEST_TIMEOUT');
    expect(normalized.status).toBe(408);
  });
});

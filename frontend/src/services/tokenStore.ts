/**
 * In-memory-only token store.
 * Refresh tokens and access tokens are NEVER persisted to localStorage or sessionStorage.
 */
interface TokenState {
  accessToken: string | null;
  refreshToken: string | null;
}

const state: TokenState = {
  accessToken: null,
  refreshToken: null,
};

export const tokenStore = {
  getAccessToken(): string | null {
    return state.accessToken;
  },
  getRefreshToken(): string | null {
    return state.refreshToken;
  },
  setTokens(accessToken: string, refreshToken: string): void {
    state.accessToken = accessToken;
    state.refreshToken = refreshToken;
  },
  clear(): void {
    state.accessToken = null;
    state.refreshToken = null;
  },
};

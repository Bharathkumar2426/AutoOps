import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { setSessionExpiredListener } from '@/services/apiClient';
import { authService } from '@/services/authService';
import { tokenStore } from '@/services/tokenStore';
import type { LoginRequest, RegisterRequest, UserResponse } from '@/types/auth';
import { AuthContext, type AuthContextValue } from './authContextDef';

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const queryClient = useQueryClient();
  const [user, setUser] = useState<UserResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [sessionExpired, setSessionExpired] = useState<boolean>(false);

  const clearAuthState = useCallback(
    (expired = false) => {
      tokenStore.clear();
      setUser(null);
      setSessionExpired(expired);
      queryClient.clear();
    },
    [queryClient],
  );

  useEffect(() => {
    setSessionExpiredListener(() => {
      clearAuthState(true);
    });
    return () => setSessionExpiredListener(null);
  }, [clearAuthState]);

  const login = useCallback(async (payload: LoginRequest): Promise<UserResponse> => {
    setIsLoading(true);
    try {
      const tokens = await authService.login(payload);
      tokenStore.setTokens(tokens.access_token, tokens.refresh_token);
      setUser(tokens.user);
      setSessionExpired(false);
      return tokens.user;
    } finally {
      setIsLoading(false);
    }
  }, []);

  const register = useCallback(async (payload: RegisterRequest): Promise<UserResponse> => {
    setIsLoading(true);
    try {
      return await authService.register(payload);
    } finally {
      setIsLoading(false);
    }
  }, []);

  const logout = useCallback(async (): Promise<void> => {
    const refreshToken = tokenStore.getRefreshToken();
    try {
      if (tokenStore.getAccessToken()) {
        await authService.logout({ refresh_token: refreshToken });
      }
    } catch {
      // Always clear local in-memory state even if server session already expired
    } finally {
      clearAuthState(false);
    }
  }, [clearAuthState]);

  const refreshProfile = useCallback(async (): Promise<UserResponse | null> => {
    if (!tokenStore.getAccessToken()) {
      return null;
    }
    const profile = await authService.getMe();
    setUser(profile);
    return profile;
  }, []);

  const clearSessionExpiredNotice = useCallback(() => {
    setSessionExpired(false);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      isAuthenticated: Boolean(user && tokenStore.getAccessToken()),
      isLoading,
      sessionExpired,
      login,
      register,
      logout,
      refreshProfile,
      clearSessionExpiredNotice,
    }),
    [
      user,
      isLoading,
      sessionExpired,
      login,
      register,
      logout,
      refreshProfile,
      clearSessionExpiredNotice,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

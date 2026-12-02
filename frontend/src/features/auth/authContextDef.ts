import { createContext } from 'react';
import type { LoginRequest, RegisterRequest, UserResponse } from '@/types/auth';

export interface AuthContextValue {
  user: UserResponse | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  sessionExpired: boolean;
  login: (payload: LoginRequest) => Promise<UserResponse>;
  register: (payload: RegisterRequest) => Promise<UserResponse>;
  logout: () => Promise<void>;
  refreshProfile: () => Promise<UserResponse | null>;
  clearSessionExpiredNotice: () => void;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

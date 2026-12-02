import type {
  LoginRequest,
  LogoutRequest,
  LogoutResponse,
  RefreshTokenRequest,
  RegisterRequest,
  TokenPairResponse,
  UserResponse,
} from '@/types/auth';
import { apiClient } from './apiClient';

export const authService = {
  async register(payload: RegisterRequest): Promise<UserResponse> {
    const res = await apiClient.post<UserResponse>('/api/v1/auth/register', payload);
    return res.data;
  },

  async login(payload: LoginRequest): Promise<TokenPairResponse> {
    const res = await apiClient.post<TokenPairResponse>('/api/v1/auth/login', payload);
    return res.data;
  },

  async refresh(payload: RefreshTokenRequest): Promise<TokenPairResponse> {
    const res = await apiClient.post<TokenPairResponse>('/api/v1/auth/refresh', payload);
    return res.data;
  },

  async logout(payload?: LogoutRequest): Promise<LogoutResponse> {
    const res = await apiClient.post<LogoutResponse>('/api/v1/auth/logout', payload ?? {});
    return res.data;
  },

  async getMe(): Promise<UserResponse> {
    const res = await apiClient.get<UserResponse>('/api/v1/auth/me');
    return res.data;
  },
};

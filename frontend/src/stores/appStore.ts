import { create } from 'zustand';
import type { UserPublic } from '@/lib/types';

interface AuthState {
  accessToken: string | null;
  user: UserPublic | null;
  initialized: boolean;
  setSession: (accessToken: string, user: UserPublic) => void;
  clearSession: () => void;
  markInitialized: () => void;
}

// Access tokens stay strictly in memory (never persisted to localStorage).
export const useAuthStore = create<AuthState>((set) => ({
  accessToken: null,
  user: null,
  initialized: false,
  setSession: (accessToken, user) => set({ accessToken, user, initialized: true }),
  clearSession: () => set({ accessToken: null, user: null, initialized: true }),
  markInitialized: () => set({ initialized: true }),
}));

interface UIState {
  sidebarCollapsed: boolean;
  selectedModel: string | null;
  selectedExperimentId: string | null;
  toggleSidebar: () => void;
  setSelectedModel: (model: string | null) => void;
  setSelectedExperimentId: (expId: string | null) => void;
}

export const useUIStore = create<UIState>((set) => ({
  sidebarCollapsed: false,
  selectedModel: null,
  selectedExperimentId: null,
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setSelectedModel: (selectedModel) => set({ selectedModel }),
  setSelectedExperimentId: (selectedExperimentId) => set({ selectedExperimentId }),
}));

import { Suspense, lazy, useEffect, type ReactNode } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { refreshAccessToken } from '@/lib/apiClient';
import { useAuthStore } from '@/stores/appStore';
import { AppShell } from '@/components/layout/AppShell';
import { Skeleton } from '@/components/ui/Primitives';

const LoginPage = lazy(() => import('@/pages/LoginPage'));
const CommandCenterPage = lazy(() => import('@/pages/CommandCenterPage'));
const ModelsPage = lazy(() => import('@/pages/ModelsPage'));
const InferenceStudioPage = lazy(() => import('@/pages/InferenceStudioPage'));
const ExplainabilityLabPage = lazy(() => import('@/pages/ExplainabilityLabPage'));
const TrainingControlPage = lazy(() => import('@/pages/TrainingControlPage'));
const GPUObservatoryPage = lazy(() => import('@/pages/GPUObservatoryPage'));
const AnalyticsPage = lazy(() => import('@/pages/AnalyticsPage'));
const ComparisonPage = lazy(() => import('@/pages/ComparisonPage'));
const HistoryPage = lazy(() => import('@/pages/HistoryPage'));
const SettingsPage = lazy(() => import('@/pages/SettingsPage'));

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
    mutations: {
      retry: false,
    },
  },
});

function SessionBootstrap({ children }: { children: ReactNode }) {
  const { initialized, markInitialized } = useAuthStore();
  useEffect(() => {
    if (initialized) return;
    void refreshAccessToken().finally(() => markInitialized());
  }, [initialized, markInitialized]);

  if (!initialized) {
    return (
      <div className="flex h-screen items-center justify-center bg-[#0B1017]">
        <Skeleton className="h-12 w-48" />
      </div>
    );
  }
  return <>{children}</>;
}

function ProtectedRoute({ children }: { children: ReactNode }) {
  const token = useAuthStore((s) => s.accessToken);
  const location = useLocation();
  if (!token) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }
  return <>{children}</>;
}

const Fallback = () => (
  <div className="space-y-4">
    <Skeleton className="h-10 w-64" />
    <Skeleton className="h-48 w-full" />
  </div>
);

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <SessionBootstrap>
          <Suspense fallback={<Fallback />}>
            <Routes>
              <Route path="/login" element={<LoginPage />} />
              <Route
                element={
                  <ProtectedRoute>
                    <AppShell />
                  </ProtectedRoute>
                }
              >
                <Route index element={<CommandCenterPage />} />
                <Route path="models" element={<ModelsPage />} />
                <Route path="inference" element={<InferenceStudioPage />} />
                <Route path="explainability" element={<ExplainabilityLabPage />} />
                <Route path="training" element={<TrainingControlPage />} />
                <Route path="gpu" element={<GPUObservatoryPage />} />
                <Route path="analytics" element={<AnalyticsPage />} />
                <Route path="comparison" element={<ComparisonPage />} />
                <Route path="history" element={<HistoryPage />} />
                <Route path="settings" element={<SettingsPage />} />
              </Route>
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </Suspense>
        </SessionBootstrap>
      </BrowserRouter>
    </QueryClientProvider>
  );
}

export default App;

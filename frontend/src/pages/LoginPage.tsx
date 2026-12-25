import { useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { useForm } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { z } from 'zod';
import { Lock } from 'lucide-react';
import { titanApi } from '@/lib/titanApi';
import { TitanAPIError } from '@/lib/apiClient';
import { useAuthStore } from '@/stores/appStore';
import { Button, ErrorBanner, Panel } from '@/components/ui/Primitives';

const loginSchema = z.object({
  username: z.string().min(1, 'Username is required').max(64),
  password: z.string().min(1, 'Password is required').max(256),
});

type LoginForm = z.infer<typeof loginSchema>;

export default function LoginPage() {
  const [error, setError] = useState<{ message: string; requestId?: string | null } | null>(null);
  const setSession = useAuthStore((s) => s.setSession);
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: string } | null)?.from ?? '/';

  const {
    register,
    handleSubmit,
    formState: { errors, isSubmitting },
  } = useForm<LoginForm>({
    resolver: zodResolver(loginSchema),
    defaultValues: { username: '', password: '' },
  });

  const onSubmit = async (values: LoginForm) => {
    setError(null);
    try {
      const resp = await titanApi.login(values.username, values.password);
      setSession(resp.access_token, resp.user);
      navigate(from, { replace: true });
    } catch (err) {
      if (err instanceof TitanAPIError) {
        setError({ message: err.message, requestId: err.requestId });
      } else {
        setError({ message: 'Unable to reach TITAN authentication service.' });
      }
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#0B1017] p-4">
      <Panel className="w-full max-w-sm p-6">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded border border-[#5DE4C7]/50 bg-[#5DE4C7]/10 font-mono text-sm font-bold text-[#5DE4C7]">
            T
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-wide text-[#EDF2F8]">TITAN Workstation</h1>
            <p className="font-mono text-[11px] text-[#8EA0B8]">FastAPI · PostgreSQL · CUDA</p>
          </div>
        </div>

        {error ? (
          <div className="mb-4">
            <ErrorBanner title="Authentication failed" message={error.message} requestId={error.requestId} />
          </div>
        ) : null}

        <form onSubmit={handleSubmit(onSubmit)} className="space-y-4" noValidate>
          <div>
            <label htmlFor="username" className="mb-1 block text-xs font-medium text-[#8EA0B8]">
              Username
            </label>
            <input
              id="username"
              type="text"
              autoComplete="username"
              {...register('username')}
              className="w-full rounded-md border border-[#263344] bg-[#0B1017] px-3 py-2 text-xs text-[#EDF2F8] focus:border-[#5DE4C7] focus:outline-none"
            />
            {errors.username ? (
              <p className="mt-1 text-[11px] text-[#F87171]">{errors.username.message}</p>
            ) : null}
          </div>

          <div>
            <label htmlFor="password" className="mb-1 block text-xs font-medium text-[#8EA0B8]">
              Password
            </label>
            <input
              id="password"
              type="password"
              autoComplete="current-password"
              {...register('password')}
              className="w-full rounded-md border border-[#263344] bg-[#0B1017] px-3 py-2 text-xs text-[#EDF2F8] focus:border-[#5DE4C7] focus:outline-none"
            />
            {errors.password ? (
              <p className="mt-1 text-[11px] text-[#F87171]">{errors.password.message}</p>
            ) : null}
          </div>

          <Button type="submit" disabled={isSubmitting} className="w-full py-2">
            <Lock className="h-3.5 w-3.5" aria-hidden="true" />
            {isSubmitting ? 'Signing in…' : 'Sign in'}
          </Button>
        </form>

        <p className="mt-5 text-[11px] leading-relaxed text-[#8EA0B8]">
          Access tokens remain in memory only; refresh sessions use HttpOnly cookies managed by the backend.
        </p>
      </Panel>
    </div>
  );
}

import { useEffect, useState } from 'react';
import { fetchArtifactBlobUrl } from '@/lib/apiClient';
import { cn } from '@/lib/utils';
import { Skeleton } from '@/components/ui/Primitives';

/**
 * Fetches protected binary artifacts via Authorization header (never puts tokens in URLs)
 * and revokes object URLs on unmount or artifactId change.
 */
export function ArtifactImage({
  artifactId,
  alt,
  className,
}: {
  artifactId: string | undefined | null;
  alt: string;
  className?: string;
}) {
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!artifactId) {
      setUrl(null);
      setError(null);
      return;
    }
    const controller = new AbortController();
    let created: string | null = null;
    setError(null);

    fetchArtifactBlobUrl(artifactId, controller.signal)
      .then((blobUrl) => {
        created = blobUrl;
        setUrl(blobUrl);
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : 'Unable to load artifact.');
        }
      });

    return () => {
      controller.abort();
      if (created) URL.revokeObjectURL(created);
    };
  }, [artifactId]);

  if (!artifactId) {
    return (
      <div className={cn('flex items-center justify-center rounded border border-dashed border-[#263344] bg-[#0B1017] text-xs text-[#8EA0B8]', className)}>
        No artifact available
      </div>
    );
  }
  if (error) {
    return (
      <div className={cn('flex items-center justify-center rounded border border-[#F87171]/30 bg-[#F87171]/10 p-3 text-center text-xs text-[#FCA5A5]', className)}>
        {error}
      </div>
    );
  }
  if (!url) {
    return <Skeleton className={cn('min-h-40 w-full', className)} />;
  }
  return <img src={url} alt={alt} className={cn('rounded border border-[#263344] bg-[#0B1017] object-contain', className)} />;
}

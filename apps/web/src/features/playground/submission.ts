import { ProblemError } from '@mrl/api-client';
import { useEffect, useRef } from 'react';
import { submitOnce } from '../models/submission';

/** A duplicate still being prepared has no receipt yet. Retry the original request while mounted. */
export function useServingSubmit() {
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  return function submit<T>(
    scope: string,
    body: unknown,
    send: (headers: Record<string, string>) => Promise<T>,
  ) {
    return submitOnce(scope, body, async (headers) => {
      for (;;) {
        try {
          return await send(headers);
        } catch (error) {
          if (!(
            error instanceof ProblemError &&
            error.status === 409 &&
            error.code === 'MRL-IDEM-001'
          ))
            throw error;
          await new Promise((resolve) => setTimeout(resolve, 1000));
          if (!mounted.current) throw error;
        }
      }
    });
  };
}

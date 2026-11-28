import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import type { CoreClient } from './core/client';
import type { SignInResult } from './ipc.registry';

/** Where the browser sends people back after sign-in (registered as a deep link). */
export const DEEP_LINK_REDIRECT = 'masterrl://auth/callback';
/** A started sign-in that never comes back ends after this long (P16 keeps flows 10 min). */
export const SIGN_IN_TIMEOUT_MS = 10 * 60_000;

export interface SignInOptions {
  core: CoreClient;
  /** Opens the sign-in page in the system browser. */
  openBrowser: (url: string) => Promise<void>;
  /** Use a loopback address instead of the deep link (Linux, where deep links may not work). */
  loopback: boolean;
  timeoutMs?: number;
}

interface Pending {
  cancel: AbortController;
  callback?: { flow: string; accept: (code: string) => void };
}

/** The sign-in page address must be the sign-in service's own: https, or a local mock. */
export function isSignInPage(url: string): boolean {
  try {
    const u = new URL(url);
    if (u.username || u.password) return false;
    const local = ['127.0.0.1', 'localhost', '[::1]'].includes(u.hostname);
    return u.protocol === 'https:' || (u.protocol === 'http:' && local);
  } catch {
    return false;
  }
}

const CLOSE_TAB = `<!doctype html><meta charset="utf-8"><title>MasterRL</title>
<p>You're signed in. You can close this tab and go back to MasterRL.</p>`;

/**
 * One sign-in at a time with Google or GitHub (P16's PKCE flow in the system browser):
 * ask the core for the sign-in page, open it, wait for the browser to come back with the code
 * (deep link `masterrl://auth/callback`, or a loopback page on Linux), then hand the code to the
 * core. Starting a second sign-in cancels the first.
 */
export class SignIn {
  private pending: Pending | null = null;

  constructor(private readonly o: SignInOptions) {}

  /** Called for the deep link and the loopback page. True when it finished the open sign-in. */
  complete(flow: string, code: string): boolean {
    const p = this.pending;
    if (!p || p.callback?.flow !== flow) return false;
    const { accept } = p.callback;
    p.callback = undefined;
    accept(code);
    return true;
  }

  /** Ends the open sign-in before its callback is submitted. */
  cancel(): boolean {
    if (!this.pending) return false;
    this.pending.cancel.abort();
    this.pending = null;
    return true;
  }

  async start(provider: 'google' | 'github'): Promise<SignInResult> {
    this.cancel();
    const attempt: Pending = { cancel: new AbortController() };
    this.pending = attempt;
    const timer = setTimeout(() => {
      if (this.pending === attempt) attempt.cancel.abort();
    }, this.o.timeoutMs ?? SIGN_IN_TIMEOUT_MS);
    const cancelled = new Promise<SignInResult>((resolve) => {
      attempt.cancel.signal.addEventListener(
        'abort',
        () => {
          resolve({ status: 'cancelled' });
        },
        {
          once: true,
        },
      );
    });
    try {
      return await Promise.race([cancelled, this.run(provider, attempt)]);
    } finally {
      clearTimeout(timer);
      if (this.pending === attempt) this.pending = null;
    }
  }

  private async run(provider: 'google' | 'github', attempt: Pending): Promise<SignInResult> {
    const signal = attempt.cancel.signal;
    const server = this.o.loopback ? createServer() : undefined;
    try {
      let redirect = DEEP_LINK_REDIRECT;
      if (server) {
        await new Promise<void>((resolve, reject) => {
          server.once('error', reject);
          server.listen({ port: 0, host: '127.0.0.1', signal }, resolve);
        });
        if (signal.aborted) return { status: 'cancelled' };
        redirect = `http://127.0.0.1:${String((server.address() as AddressInfo).port)}/callback`;
      }
      const started = await this.o.core.call<{ authorize_url: string; flow_id: string }>(
        'POST',
        '/api/v1/auth/login',
        { provider, redirect_uri: redirect },
      );
      if (signal.aborted) return { status: 'cancelled' };
      if (!started.ok) return { status: 'failed', ...started.failure };
      const { authorize_url: page, flow_id: flow } = started.value;
      if (!isSignInPage(page)) {
        return {
          status: 'failed',
          code: 'MRL-AUTH-161',
          detail: 'The sign-in page address was not one the app trusts.',
        };
      }
      const code = await new Promise<string | null>((resolve) => {
        attempt.callback = { flow, accept: resolve };
        signal.addEventListener(
          'abort',
          () => {
            resolve(null);
          },
          { once: true },
        );
        server?.on('request', (req, res) => {
          try {
            const url = new URL(req.url ?? '/', 'http://127.0.0.1');
            const f = url.searchParams.get('flow');
            const c = url.searchParams.get('code');
            if (
              req.method === 'GET' &&
              url.pathname === '/callback' &&
              f &&
              c &&
              this.complete(f, c)
            ) {
              res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }).end(CLOSE_TAB);
              return;
            }
          } catch {
            // Invalid callback URL.
          }
          res.writeHead(404).end();
        });
        void this.o.openBrowser(page).catch(() => {
          resolve(null);
        });
      });
      if (!code || this.pending !== attempt) return { status: 'cancelled' };
      if (this.pending === attempt) this.pending = null;
      const done = await this.o.core.call('POST', '/api/v1/auth/callback', { flow_id: flow, code });
      return done.ok ? { status: 'signed_in' } : { status: 'failed', ...done.failure };
    } catch {
      return {
        status: 'failed',
        code: 'MRL-AUTH-161',
        detail: 'The sign-in callback could not start.',
      };
    } finally {
      server?.close();
    }
  }
}

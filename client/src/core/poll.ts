/**
 * Generic polling helpers used by Sam3dClient.waitForJob, also exported for
 * direct use. Zero dependencies; works in any environment with AbortSignal.
 */

export const DEFAULT_POLL_INTERVAL_MS = 1500;
export const DEFAULT_POLL_TIMEOUT_MS = 600_000;

export interface PollOptions<T> {
  /** Delay between poll attempts. Default 1500 ms. */
  intervalMs?: number;
  /** Total budget before the timeout error is thrown. Default 600 000 ms. */
  timeoutMs?: number;
  signal?: AbortSignal;
  /** Called with every polled value, including the final one. */
  onUpdate?: (value: T) => void;
  /** Factory for the error thrown on timeout (defaults to a plain Error named "TimeoutError"). */
  timeoutError?: () => Error;
}

function abortReason(signal: AbortSignal): Error {
  const reason: unknown = signal.reason;
  if (reason instanceof Error) return reason;
  if (typeof DOMException !== "undefined") {
    return new DOMException("The operation was aborted.", "AbortError");
  }
  const err = new Error("The operation was aborted.");
  err.name = "AbortError";
  return err;
}

/** Throws the signal's abort reason (or an AbortError) if the signal is aborted. */
export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) throw abortReason(signal);
}

/** Abortable sleep. Rejects with the abort reason if the signal fires. */
export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortReason(signal));
      return;
    }
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(abortReason(signal as AbortSignal));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function defaultTimeoutError(timeoutMs: number): Error {
  const err = new Error(`polling timed out after ${timeoutMs} ms`);
  err.name = "TimeoutError";
  return err;
}

/**
 * Repeatedly calls `fetchOnce` until `isDone(value)` is true, sleeping
 * `intervalMs` between attempts. Resolves with the final value; throws on
 * abort or when `timeoutMs` elapses without completion.
 */
export async function pollUntil<T>(
  fetchOnce: (signal?: AbortSignal) => Promise<T>,
  isDone: (value: T) => boolean,
  options: PollOptions<T> = {},
): Promise<T> {
  const intervalMs = options.intervalMs ?? DEFAULT_POLL_INTERVAL_MS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_POLL_TIMEOUT_MS;
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    throwIfAborted(options.signal);
    const value = await fetchOnce(options.signal);
    options.onUpdate?.(value);
    if (isDone(value)) return value;
    const remaining = deadline - Date.now();
    if (remaining <= 0) {
      throw options.timeoutError ? options.timeoutError() : defaultTimeoutError(timeoutMs);
    }
    await sleep(Math.min(intervalMs, remaining), options.signal);
  }
}

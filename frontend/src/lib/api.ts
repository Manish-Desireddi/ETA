/**
 * Safe API client for CascadeETA frontend.
 * Guards against raw HTML proxy errors (e.g. 502/504 Bad Gateway from Next.js rewrites
 * when FastAPI backend on port 8080 is down) and parses JSON responses safely.
 * Authored and engineered by Manish Kumar Desireddi.
 */

export class ApiError extends Error {
  public status: number;
  public statusText: string;
  public isProxyError: boolean;

  constructor(message: string, status: number, statusText: string, isProxyError: boolean = false) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.statusText = statusText;
    this.isProxyError = isProxyError;
  }
}

/** The caller cancelled the request, which is not a failure to report. */
export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

export function errorMessage(err: unknown, fallback: string): string {
  return (err instanceof Error && err.message) || fallback;
}

export async function apiFetch<T>(url: string, options?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, options);
  } catch (err) {
    if (isAbortError(err)) {
      throw err;
    }
    throw new ApiError(
      "Network connection failure: unable to reach server. Please verify your connection.",
      0,
      "NetworkError"
    );
  }

  const contentType = res.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");

  if (!res.ok || !isJson) {
    // A sleeping host answers with HTML or plain text at its edge. The API always answers in JSON,
    // so its own 429 and 503 fall through and show their message.
    if (!isJson && (contentType.includes("text/html") || [429, 502, 503, 504].includes(res.status))) {
      const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL || "configured endpoint";
      throw new ApiError(
        `Forecast service at ${backendUrl} is asleep or unreachable.`,
        res.status,
        res.statusText,
        true
      );
    }

    // Try reading JSON detail if available
    if (isJson) {
      try {
        const errJson = await res.json();
        const msg = errJson.detail || errJson.message || `Server returned HTTP ${res.status}`;
        throw new ApiError(msg, res.status, res.statusText);
      } catch (e) {
        if (e instanceof ApiError) throw e;
      }
    }

    const rawText = await res.text().catch(() => "");
    throw new ApiError(
      rawText ? `Server returned HTTP ${res.status}: ${rawText.slice(0, 100)}` : `Server returned HTTP ${res.status}`,
      res.status,
      res.statusText
    );
  }

  return (await res.json()) as T;
}
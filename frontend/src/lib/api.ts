/**
 * Safe API client for CascadeETA frontend.
 * Guards against raw HTML proxy errors (e.g. 502/504 Bad Gateway from Next.js rewrites
 * when FastAPI backend on port 8000 is down) and parses JSON responses safely.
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

export async function apiFetch<T>(url: string, options?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, options);
  } catch (err: any) {
    if (err?.name === "AbortError" || (err instanceof DOMException && err.name === "AbortError")) {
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
    // If backend is unreachable or returning HTML proxy error (e.g. 502, 503, 504)
    if (contentType.includes("text/html") || [502, 503, 504].includes(res.status)) {
      const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL || "configured endpoint";
      throw new ApiError(
        `Backend API service at ${backendUrl} is unreachable. Ensure the FastAPI server is running to sync live telemetry.`,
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
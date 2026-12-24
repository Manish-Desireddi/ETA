import { NextRequest, NextResponse } from "next/server";

/**
 * Identifies this site to the backend before /api/* is proxied (see rewrites in next.config.mjs).
 * Runs on the server, so BACKEND_API_KEY never reaches the browser.
 */
export function middleware(request: NextRequest) {
  const headers = new Headers(request.headers);
  // Visitors must not be able to set these themselves.
  headers.delete("x-api-key");
  headers.delete("x-client-ip");

  const key = process.env.BACKEND_API_KEY;
  if (key) headers.set("x-api-key", key);
  const clientIp = request.headers.get("x-real-ip");
  if (clientIp) headers.set("x-client-ip", clientIp);

  return NextResponse.next({ request: { headers } });
}

export const config = { matcher: "/api/:path*" };

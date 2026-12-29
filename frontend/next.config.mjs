import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

// Capture any host-provided backend URL before reading ../.env or ../.env.example
const hostBackendUrl = process.env.BACKEND_URL || process.env.NEXT_PUBLIC_BACKEND_URL;

// Load root .env (or fall back to .env.example)
const __dirname = path.dirname(fileURLToPath(import.meta.url));
let envPath = path.resolve(__dirname, '../.env');
if (!fs.existsSync(envPath)) {
  const examplePath = path.resolve(__dirname, '../.env.example');
  if (fs.existsSync(examplePath)) {
    envPath = examplePath;
  }
}
if (fs.existsSync(envPath)) {
  const envContent = fs.readFileSync(envPath, 'utf-8');
  for (const line of envContent.split('\n')) {
    const trimmed = line.trim();
    if (trimmed && !trimmed.startsWith('#') && trimmed.includes('=')) {
      const idx = trimmed.indexOf('=');
      const key = trimmed.slice(0, idx).trim();
      const val = trimmed.slice(idx + 1).trim();
      if (!process.env[key]) {
        process.env[key] = val;
      }
    }
  }
}

// Host-provided cloud variables strictly supersede file fallbacks
const backendUrl = hostBackendUrl || process.env.BACKEND_URL || process.env.NEXT_PUBLIC_BACKEND_URL;
if (!backendUrl) {
  throw new Error("Missing required environment variable 'BACKEND_URL' or 'NEXT_PUBLIC_BACKEND_URL'. Zero-fallback policy enforced.");
}

// Ensure both variables are consistently defined in process.env for client/server bundles
process.env.BACKEND_URL = backendUrl;
if (!process.env.NEXT_PUBLIC_BACKEND_URL) {
  process.env.NEXT_PUBLIC_BACKEND_URL = backendUrl;
}

// React's development build evaluates strings for its error overlay; production never does.
const devEval = process.env.NODE_ENV === 'development' ? " 'unsafe-eval'" : '';

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  eslint: {
    // CI runs `npm run lint` as its own step.
    ignoreDuringBuilds: true,
  },
  env: {
    NEXT_PUBLIC_APP_URL: process.env.NEXT_PUBLIC_APP_URL,
    NEXT_PUBLIC_BACKEND_URL: process.env.NEXT_PUBLIC_BACKEND_URL,
  },
  async redirects() {
    return [
      {
        source: '/dashboard',
        destination: '/',
        permanent: true,
      },
      {
        source: '/eta',
        destination: '/',
        permanent: true,
      },
    ];
  },
  async rewrites() {
    return [
      {
        source: '/api/:path*',
        destination: `${backendUrl}/api/:path*`,
      },
    ];
  },
  async headers() {
    return [
      {
        source: '/(.*)',
        headers: [
          {
            key: 'X-Frame-Options',
            value: 'DENY',
          },
          {
            key: 'X-Content-Type-Options',
            value: 'nosniff',
          },
          {
            key: 'Referrer-Policy',
            value: 'strict-origin-when-cross-origin',
          },
          {
            key: 'Permissions-Policy',
            value: 'camera=(), microphone=(), geolocation=()',
          },
          {
            key: 'Strict-Transport-Security',
            value: 'max-age=63072000; includeSubDomains; preload',
          },
          {
            key: 'Content-Security-Policy',
            value: `default-src 'self'; script-src 'self' 'unsafe-inline'${devEval}; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'self' ${backendUrl}; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none';`,
          },
        ],
      },
    ];
  },
};

export default nextConfig;
import net from 'node:net';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
let envPath = path.resolve(__dirname, '../../.env');
if (!fs.existsSync(envPath)) {
  const examplePath = path.resolve(__dirname, '../../.env.example');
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

if (!process.env.FRONTEND_PRIMARY_PORT || !process.env.FRONTEND_FALLBACK_PORT) {
  throw new Error("Missing required environment variables 'FRONTEND_PRIMARY_PORT' or 'FRONTEND_FALLBACK_PORT'. Zero-fallback policy enforced.");
}

const primaryPort = parseInt(process.env.FRONTEND_PRIMARY_PORT, 10);
const fallbackPort = parseInt(process.env.FRONTEND_FALLBACK_PORT, 10);
const mode = process.argv[2] === 'start' ? 'start' : 'dev';

function isPortAvailable(port) {
  return new Promise((resolve) => {
    const server = net.createServer();
    server.once('error', (err) => {
      if (err.code === 'EADDRINUSE') {
        resolve(false);
      } else {
        resolve(false);
      }
    });
    server.once('listening', () => {
      server.close(() => resolve(true));
    });
    server.listen(port, '0.0.0.0');
  });
}

async function main() {
  const primaryFree = await isPortAvailable(primaryPort);
  let selectedPort = primaryPort;

  if (primaryFree) {
    console.log(`[CascadeETA] Primary port ${primaryPort} is available. Launching Next.js ${mode}...`);
  } else {
    console.log(`[CascadeETA] Notice: Primary port ${primaryPort} is in use (EADDRINUSE). Auto-failing over to fallback port ${fallbackPort}...`);
    selectedPort = fallbackPort;
  }

  const isWindows = process.platform === 'win32';
  const npxCmd = isWindows ? 'npx.cmd' : 'npx';
  const frontendDir = path.resolve(__dirname, '..');

  const child = spawn(npxCmd, ['next', mode, '-p', selectedPort.toString()], {
    cwd: frontendDir,
    stdio: 'inherit',
    env: { ...process.env, PORT: selectedPort.toString() },
    shell: isWindows,
  });

  child.on('exit', (code, signal) => {
    process.exit(code ?? (signal ? 1 : 0));
  });
}

main().catch((err) => {
  console.error('[CascadeETA] Failed to launch frontend:', err);
  process.exit(1);
});
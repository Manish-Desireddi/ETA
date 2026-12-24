import { defineConfig, devices } from "@playwright/test";

const isCi = Boolean(process.env.CI);

/** Runs against the real forecast service and a production build; run `npm run build` first. */
export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  expect: { timeout: 10_000 },
  forbidOnly: isCi,
  retries: isCi ? 1 : 0,
  workers: 2,
  reporter: isCi ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: "http://localhost:3000",
    trace: "retain-on-failure",
    // Developers use the Chrome they already have; CI installs Playwright's own browser.
    channel: isCi ? undefined : "chrome",
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 860 } }, testIgnore: /mobile/ },
    { name: "mobile", use: { ...devices["Pixel 7"] }, testMatch: /mobile/ },
  ],
  webServer: [
    {
      command: "python -m uvicorn src.api.main:app --port 8080",
      cwd: "..",
      url: "http://localhost:8080/api/health",
      timeout: 120_000,
      reuseExistingServer: !isCi,
      // The suite loads the page far more often than one visitor would.
      env: { RATE_LIMIT_PER_MINUTE: "0", SIMULATE_LIMIT_PER_MINUTE: "0" },
    },
    { command: "npx next start -p 3000", url: "http://localhost:3000", timeout: 60_000, reuseExistingServer: !isCi },
  ],
});

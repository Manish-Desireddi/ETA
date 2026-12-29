import { readFile } from "node:fs/promises";
import { expect, test, type Page } from "@playwright/test";

const forecast = (page: Page) => page.getByRole("region", { name: "Trip forecast" });
const trips = (page: Page) => page.getByRole("region", { name: "Shipments", exact: true }).getByRole("button", { name: /^Shipment trip-/ });

test.beforeEach(async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => message.type() === "error" && errors.push(message.text()));
  await page.goto("/");
  await expect(forecast(page).getByText("Projected arrival")).toBeVisible();
  // Browser errors, including blocked scripts, fail the test that caused them.
  (page as Page & { errors: string[] }).errors = errors;
});

test.afterEach(async ({ page }) => {
  expect((page as Page & { errors: string[] }).errors).toEqual([]);
});

test("opening a trip shows its forecast and keeps it in the address", async ({ page }) => {
  const second = trips(page).nth(1);
  const id = (await second.getAttribute("aria-label"))!.match(/trip-\d+/)![0];
  await second.click();
  await expect(page).toHaveURL(new RegExp(`shipment=${id}`));
  await expect(forecast(page).getByTitle(id)).toBeVisible();
  await page.reload();
  await expect(forecast(page).getByTitle(id)).toBeVisible();
});

test("a scenario is labelled and can be left", async ({ page }) => {
  const arrival = forecast(page).getByText("Projected arrival").locator("..");
  const before = (await arrival.textContent())!;

  await page.getByRole("button", { name: "What if" }).click();
  await page.getByLabel("Driving speed against normal").fill("0.6");
  await page.getByRole("button", { name: "Show the effect" }).click();

  await expect(forecast(page).getByText("Scenario, not the forecast.")).toBeVisible();
  await expect(forecast(page).getByText("Projected arrival")).toHaveCount(0);
  expect(await forecast(page).getByText("Scenario arrival").locator("..").textContent()).not.toContain(before.replace("Projected arrival", ""));

  await page.getByRole("button", { name: "Back to forecast" }).click();
  await expect(forecast(page).getByText("Scenario, not the forecast.")).toHaveCount(0);
  await expect(arrival).toHaveText(before);
  await expect(page.getByLabel("Driving speed against normal")).toHaveValue("1");
});

test("badges describe each trip and stage without contradicting its numbers", async ({ page }) => {
  const list = page.getByRole("region", { name: "Shipments", exact: true });
  await expect(list.getByText("Very low").first()).toBeVisible();
  await expect(list.getByText(/on time/i)).toHaveCount(0);

  const stages = forecast(page).getByRole("button", { name: /^Stage \d+: / });
  const minutes = (text: string) => {
    const [, sign, value, unit] = text.match(/Vs\. typical\s*([+-]?)([\d.]+)\s*(min|h)/)!;
    return (sign === "-" ? -1 : 1) * Number(value) * (unit === "h" ? 60 : 1);
  };
  for (const stage of await stages.all()) {
    const text = await stage.innerText().then((t) => t.replace(/VS\. TYPICAL/, "Vs. typical"));
    const off = minutes(text);
    // A minute either side of the limit can round to it.
    if (off > 16) expect(text).toContain("Slower than usual");
    else if (off < -16) expect(text).toContain("Faster than usual");
    else if (Math.abs(off) < 14) expect(text).toContain("About usual");
  }
});

test("search engines get a robots file and a sitemap", async ({ request }) => {
  expect(await (await request.get("/robots.txt")).text()).toContain("/sitemap.xml");
  expect(await (await request.get("/sitemap.xml")).text()).toContain("/privacy</loc>");
});

test("switching trips drops the scenario", async ({ page }) => {
  await page.getByRole("button", { name: "What if" }).click();
  await page.getByLabel("Driving speed against normal").fill("0.6");
  await page.getByRole("button", { name: "Show the effect" }).click();
  await expect(forecast(page).getByText("Scenario, not the forecast.")).toBeVisible();
  await trips(page).nth(1).click();
  await expect(forecast(page).getByText("Projected arrival")).toBeVisible();
  await expect(forecast(page).getByText("Scenario, not the forecast.")).toHaveCount(0);
});

test("a lower alert level lists at least as many trips and is remembered", async ({ page }) => {
  const count = async () => Number((await page.getByText(/^Needs attention \(\d+\)$/).innerText()).match(/\d+/)![0]);
  await page.getByRole("button", { name: /^Alerts/ }).click();
  const level = page.getByLabel("Alert me when late risk reaches");
  await level.selectOption({ label: "60%" });
  const strict = await count();
  await level.selectOption({ label: "20%" });
  expect(await count()).toBeGreaterThan(strict);
  await page.reload();
  await page.getByRole("button", { name: /^Alerts/ }).click();
  await expect(level).toHaveValue("0.2");
});

test("the CSV holds exactly the listed trips", async ({ page }) => {
  await page.getByRole("button", { name: /^Critical/ }).click();
  const listed = await trips(page).count();
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: /^Export/ }).click()]);
  const lines = (await readFile(await download.path(), "utf-8")).trim().split("\r\n");
  expect(lines).toHaveLength(listed + 1);
  expect(lines[0]).toContain("shipment_id");
  for (const line of lines.slice(1)) expect(line).toContain("CRITICAL");
});

test("the map zooms, pans and opens a truck", async ({ page }) => {
  await page.getByRole("button", { name: "All trucks" }).click();
  const map = page.getByRole("group", { name: /^Trucks on the road/ });
  const trucks = map.getByRole("button");
  const all = await trucks.count();
  expect(all).toBeGreaterThan(20);

  await page.getByRole("button", { name: "Zoom in" }).click();
  await page.getByRole("button", { name: "Zoom in" }).click();
  await expect.poll(() => trucks.count()).toBeLessThan(all);

  const urlBefore = page.url();
  const first = await trucks.first().locator("circle").last().getAttribute("cx");
  await map.scrollIntoViewIfNeeded();
  const box = (await map.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 60, box.y + box.height / 2 + 20, { steps: 5 });
  await page.mouse.up();
  await expect(trucks.first().locator("circle").last()).not.toHaveAttribute("cx", first!);
  expect(page.url()).toBe(urlBefore);

  await page.getByRole("button", { name: "Reset the map" }).click();
  await expect(trucks).toHaveCount(all);
  // The trip already open may be on any marker; opening that one would change nothing.
  const openTrip = new URL(urlBefore).searchParams.get("shipment")!.slice(-6);
  await trucks.and(page.locator(`:not([aria-label*="${openTrip}"])`)).last().press("Enter");
  await expect(page).not.toHaveURL(urlBefore);
});

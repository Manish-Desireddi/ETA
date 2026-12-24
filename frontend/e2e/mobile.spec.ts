import { expect, test } from "@playwright/test";

test("the privacy bar covers no control and the page does not scroll sideways", async ({ page }) => {
  await page.goto("/");
  const bar = page.getByRole("complementary", { name: "Privacy choice" });
  const nav = page.getByRole("navigation", { name: "Switch view" });
  await expect(bar).toBeVisible();
  await expect
    .poll(async () => (await nav.boundingBox())!.y + (await nav.boundingBox())!.height)
    .toBeLessThanOrEqual((await bar.boundingBox())!.y + 1);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0);

  await bar.getByRole("button", { name: "Only what is needed" }).click();
  await expect(bar).toHaveCount(0);
  await page.reload();
  await expect(nav).toBeVisible();
  await expect(bar).toHaveCount(0);
});

test("each view opens from the bottom bar", async ({ page }) => {
  await page.goto("/");
  const nav = page.getByRole("navigation", { name: "Switch view" });
  await nav.getByRole("button", { name: "Trips" }).click();
  await page.getByRole("button", { name: /^Shipment trip-/ }).nth(1).click();
  await expect(page.getByText("Projected arrival")).toBeVisible();
  await nav.getByRole("button", { name: "Why & what if" }).click();
  await expect(page.getByRole("heading", { name: /^Why stage \d+ takes this long$/ })).toBeVisible();
});

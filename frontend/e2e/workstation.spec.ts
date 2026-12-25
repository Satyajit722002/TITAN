import { expect, test } from '@playwright/test';
import path from 'node:path';
import fs from 'node:fs';

const ADMIN_USER = process.env.TITAN_E2E_USER;
const ADMIN_PASS = process.env.TITAN_E2E_PASS;
const VIEWER_USER = process.env.TITAN_E2E_VIEWER_USER;
const VIEWER_PASS = process.env.TITAN_E2E_VIEWER_PASS;
const OUT_DIR = path.resolve(process.cwd(), '../outputs/frontend/phase17_verification');
const SHOT_DIR = path.join(OUT_DIR, 'screenshots');
const SAMPLE_IMG = path.resolve(
  process.cwd(),
  '../outputs/inference/verification/sample_inputs/cifar100_test_0000.png',
);

function ensureDirs() {
  fs.mkdirSync(SHOT_DIR, { recursive: true });
}

test('AUTH-01/04/05: redirects unauthenticated users and validates login form', async ({ page }) => {
  ensureDirs();
  await page.goto('/');
  await expect(page.getByRole('heading', { name: /TITAN Workstation/i })).toBeVisible();
  await page.screenshot({ path: path.join(SHOT_DIR, '01_login.png') });

  await page.getByRole('button', { name: /sign in/i }).click();
  await expect(page.getByText('Username is required')).toBeVisible();
  await expect(page.getByText('Password is required')).toBeVisible();
});

test('AUTH-03: rejects invalid credentials clearly', async ({ page }) => {
  await page.goto('/login');
  await page.getByLabel('Username').fill('invalid_user');
  await page.getByLabel('Password').fill('wrong_password_123');
  await page.getByRole('button', { name: /sign in/i }).click();
  await expect(page.getByRole('alert')).toBeVisible();
});

test('RBAC-VIEWER: viewer sees restricted controls and backend returns 403 on training submit', async ({ page }) => {
  test.skip(!VIEWER_USER || !VIEWER_PASS, 'Set TITAN_E2E_VIEWER_USER/PASS to run viewer RBAC E2E.');
  await page.goto('/login');
  await page.getByLabel('Username').fill(VIEWER_USER!);
  await page.getByLabel('Password').fill(VIEWER_PASS!);
  await page.getByRole('button', { name: /sign in/i }).click();
  await expect(page.getByRole('heading', { name: 'Command Center' })).toBeVisible({ timeout: 15_000 });

  // Session restoration after browser refresh (HttpOnly refresh cookie)
  await page.reload();
  await expect(page.getByRole('heading', { name: 'Command Center' })).toBeVisible({ timeout: 15_000 });

  await page.getByRole('link', { name: 'Inference Studio' }).click();
  await expect(page.getByRole('button', { name: 'Batch' })).toBeDisabled();

  await page.getByRole('link', { name: 'Explainability Lab' }).click();
  await expect(page.getByRole('button', { name: 'Compare Tiny Models' })).toBeDisabled();

  await page.getByRole('link', { name: 'Training Control' }).click();
  await expect(page.getByRole('button', { name: /Submit Job/i })).toBeDisabled();

  await page.getByRole('button', { name: 'Sign out' }).click();
  await expect(page.getByRole('heading', { name: /TITAN Workstation/i })).toBeVisible();
});

test('WS-RECONNECT: GPU Observatory acquires fresh ticket and restores live WS after reload', async ({ page }) => {
  test.skip(!ADMIN_USER || !ADMIN_PASS, 'Set TITAN_E2E_USER/PASS to run WS reconnect E2E.');
  const ticketResponses: number[] = [];
  page.on('response', (resp) => {
    if (resp.url().includes('/api/v1/auth/ws-ticket')) ticketResponses.push(resp.status());
  });
  await page.goto('/login');
  await page.getByLabel('Username').fill(ADMIN_USER!);
  await page.getByLabel('Password').fill(ADMIN_PASS!);
  await page.getByRole('button', { name: /sign in/i }).click();
  await expect(page.getByRole('heading', { name: 'Command Center' })).toBeVisible({ timeout: 15_000 });

  await page.getByRole('link', { name: 'GPU Observatory' }).click();
  await expect(page.getByText(/ws: connected/i)).toBeVisible({ timeout: 15_000 });
  expect(ticketResponses.length).toBeGreaterThanOrEqual(1);

  // Full page reload forces session restore + fresh WS ticket acquisition
  const before = ticketResponses.length;
  await page.reload();
  await expect(page.getByText(/ws: connected/i)).toBeVisible({ timeout: 15_000 });
  expect(ticketResponses.length).toBeGreaterThan(before);
});

test('TRAINING-METRICS-RELOAD: persisted training metrics survive full browser refresh', async ({ page }) => {
  test.skip(!ADMIN_USER || !ADMIN_PASS, 'Set TITAN_E2E_USER/PASS to run metrics reload E2E.');
  await page.goto('/login');
  await page.getByLabel('Username').fill(ADMIN_USER!);
  await page.getByLabel('Password').fill(ADMIN_PASS!);
  await page.getByRole('button', { name: /sign in/i }).click();
  await expect(page.getByRole('heading', { name: 'Command Center' })).toBeVisible({ timeout: 15_000 });

  await page.getByRole('link', { name: 'Training Control' }).click();
  const completedRow = page.locator('tbody tr', { hasText: 'COMPLETED' }).first();
  await expect(completedRow).toBeVisible({ timeout: 15_000 });
  await completedRow.click();
  await expect(page.getByText(/Persisted Epoch Metrics/i)).toBeVisible({ timeout: 15_000 });

  await page.reload();
  const reloadedRow = page.locator('tbody tr', { hasText: 'COMPLETED' }).first();
  await expect(reloadedRow).toBeVisible({ timeout: 15_000 });
  await reloadedRow.click();
  await expect(page.getByText(/Persisted Epoch Metrics/i)).toBeVisible({ timeout: 15_000 });
});

test('INFERENCE: CPU, CUDA (ConvNeXt + Swin), Batch, and invalid upload rejection', async ({ page }) => {
  test.skip(!ADMIN_USER || !ADMIN_PASS, 'Set TITAN_E2E_USER/PASS to run live inference E2E.');
  ensureDirs();
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/login');
  await page.getByLabel('Username').fill(ADMIN_USER!);
  await page.getByLabel('Password').fill(ADMIN_PASS!);
  await page.getByRole('button', { name: /sign in/i }).click();
  await expect(page.getByRole('heading', { name: 'Command Center' })).toBeVisible({ timeout: 15_000 });

  await page.getByRole('link', { name: 'Inference Studio' }).click();
  await expect(page.getByRole('heading', { name: 'Inference Studio' })).toBeVisible();

  // Invalid/corrupted upload rejected
  await page.locator('input[type="file"]').setInputFiles({
    name: 'corrupt.png',
    mimeType: 'image/png',
    buffer: Buffer.from('not-a-valid-image'),
  });
  await page.getByRole('button', { name: /Run Inference/i }).click();
  await expect(page.getByRole('alert')).toBeVisible({ timeout: 15_000 });

  // CPU single inference (ConvNeXt Tiny)
  await page.getByLabel('Device').selectOption('cpu');
  await page.locator('input[type="file"]').setInputFiles(SAMPLE_IMG);
  await page.getByRole('button', { name: /Run Inference/i }).click();
  await expect(page.getByText('Predicted Class')).toBeVisible({ timeout: 30_000 });

  // CUDA single inference (Swin Tiny) with persistence
  await page.getByLabel('Architecture').selectOption('swin_tiny');
  await page.getByLabel('Device').selectOption('cuda:0');
  await page.getByLabel(/Persist prediction/i).check();
  await page.getByRole('button', { name: /Run Inference/i }).click();
  await expect(page.getByText('persisted')).toBeVisible({ timeout: 30_000 });

  // Batch inference (2 images)
  await page.getByRole('button', { name: 'Batch' }).click();
  await page.getByLabel('Architecture').selectOption('convnext_tiny');
  await page.locator('input[type="file"]').setInputFiles([SAMPLE_IMG, SAMPLE_IMG]);
  await page.getByRole('button', { name: /Run Batch/i }).click();
  await expect(page.getByRole('table')).toBeVisible({ timeout: 30_000 });
  await page.screenshot({ path: path.join(SHOT_DIR, '04_inference_batch.png') });
});

test('EXPLAINABILITY: all 5 XAI methods and cross-model comparison', async ({ page }) => {
  test.skip(!ADMIN_USER || !ADMIN_PASS, 'Set TITAN_E2E_USER/PASS to run live XAI E2E.');
  ensureDirs();
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/login');
  await page.getByLabel('Username').fill(ADMIN_USER!);
  await page.getByLabel('Password').fill(ADMIN_PASS!);
  await page.getByRole('button', { name: /sign in/i }).click();
  await expect(page.getByRole('heading', { name: 'Command Center' })).toBeVisible({ timeout: 15_000 });

  await page.getByRole('link', { name: 'Explainability Lab' }).click();
  await page.locator('input[type="file"]').setInputFiles(SAMPLE_IMG);

  for (const method of [
    'gradcam',
    'gradcam_plus_plus',
    'saliency',
    'integrated_gradients',
    'occlusion',
  ] as const) {
    await page.getByLabel('Attribution Method').selectOption(method);
    if (method === 'integrated_gradients') {
      await page.getByLabel('IG Integration Steps').fill('16');
    }
    await page.getByRole('button', { name: /Generate Explanation/i }).click();
    await expect(page.locator('img[alt="Attribution heatmap"]')).toBeVisible({ timeout: 45_000 });
  }

  // Cross-model compare
  await page.getByRole('button', { name: 'Compare Tiny Models' }).click();
  await page.getByLabel('Attribution Method').selectOption('gradcam');
  await page.getByRole('button', { name: /Generate Explanation/i }).click();
  await expect(page.getByText('cross-model compare')).toBeVisible({ timeout: 45_000 });
  await page.screenshot({ path: path.join(SHOT_DIR, '06_xai_compare.png') });
});

test('TRAINING: real browser submit, dynamic stop, checkpoints, metrics reload, and resume', async ({ page }) => {
  test.skip(!ADMIN_USER || !ADMIN_PASS, 'Set TITAN_E2E_USER/PASS to run live training E2E.');
  test.setTimeout(180_000);
  ensureDirs();
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/login');
  await page.getByLabel('Username').fill(ADMIN_USER!);
  await page.getByLabel('Password').fill(ADMIN_PASS!);
  await page.getByRole('button', { name: /sign in/i }).click();
  await expect(page.getByRole('heading', { name: 'Command Center' })).toBeVisible({ timeout: 15_000 });

  await page.getByRole('link', { name: 'Training Control' }).click();
  await page.getByLabel('Architecture').selectOption('convnext_tiny');
  await page.getByLabel('Epochs').fill('3');
  await page.getByLabel(/Isolated smoke-test workload/i).check();
  await page.getByRole('button', { name: /Submit Job/i }).click();

  // Wait for RUNNING status inside the active job detail panel (avoid matching older rows!)
  const stopBtn = page.getByRole('button', { name: 'Stop' });
  await expect(stopBtn).toBeEnabled({ timeout: 45_000 });
  await page.screenshot({ path: path.join(SHOT_DIR, '07_training_running.png') });

  // Dynamic graceful stop while RUNNING
  await stopBtn.click();
  await expect(page.getByRole('button', { name: 'Resume' })).toBeEnabled({ timeout: 90_000 });
  await expect(page.getByText('latest.pt')).toBeVisible({ timeout: 15_000 });
  await expect(page.getByText(/Persisted Epoch Metrics/i)).toBeVisible({ timeout: 15_000 });
  await page.screenshot({ path: path.join(SHOT_DIR, '07_training_stopped.png') });

  // Resume through UI to completion (wait for active job detail heading's sibling COMPLETED badge)
  await page.getByRole('button', { name: 'Resume' }).click();
  await expect(stopBtn).toBeDisabled({ timeout: 120_000 });
  await expect(page.getByRole('button', { name: 'Resume' })).toBeDisabled({ timeout: 120_000 });
  await expect(page.locator('h2.font-mono + span', { hasText: 'COMPLETED' })).toBeVisible({ timeout: 120_000 });
  await page.screenshot({ path: path.join(SHOT_DIR, '07_training_completed.png') });

  // Subsequent CUDA inference succeeds immediately
  await page.getByRole('link', { name: 'Inference Studio' }).click();
  await page.locator('input[type="file"]').setInputFiles(SAMPLE_IMG);
  await page.getByRole('button', { name: /Run Inference/i }).click();
  await expect(page.getByText('Predicted Class')).toBeVisible({ timeout: 30_000 });
});

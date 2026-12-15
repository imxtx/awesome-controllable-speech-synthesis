import { chromium } from 'playwright-core'
import { preview } from 'vite'
import assert from 'node:assert/strict'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
const server = await preview({ preview: { host: '127.0.0.1', port: 4178, strictPort: true } })
const browser = await chromium.launch({ channel: 'chrome' })
try {
  const url = server.resolvedUrls!.local[0]
  for (const width of [1366, 390, 320]) {
    const page = await browser.newPage({ viewport: { width, height: width > 800 ? 960 : 850 } })
    const errors: string[] = []
    page.on('pageerror', (err) => errors.push(err.message))
    page.setDefaultTimeout(4500)
    await page.goto(url)
    await page.locator('article').first().waitFor()
    await page.evaluate(() => document.fonts.ready)
    await page.screenshot({ path: join(tmpdir(), 'tts-' + width + '.png') })
    assert.equal(await page.locator('article').count(), 20)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    // Exercise copying without changing the host clipboard.
    await page.evaluate(() => {
      let value = ''
      Object.defineProperty(navigator, 'clipboard', {
        value: {
          async writeText(text: string) {
            value = text
          },
          async readText() {
            return value
          },
        },
      })
    })
    const cite = page.getByRole('button', { name: 'Cite This Survey', exact: true })
    await cite.click()
    const entry = page.getByLabel('BibTeX citation')
    const bibtex = await entry.inputValue()
    assert.ok(bibtex.startsWith('@inproceedings{xie-etal-2025-towards,'))
    await page.screenshot({ path: join(tmpdir(), 'citation-' + width + '.png') })
    const copy = page.getByRole('button', { name: 'Copy BibTeX' })
    await copy.click()
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), bibtex)
    await page.keyboard.press('Escape')
    assert.ok(await cite.evaluate((el) => document.activeElement === el))
    await page.evaluate(() => {
      navigator.clipboard.writeText = async () => {
        throw Error('Denied')
      }
    })
    await cite.click()
    await copy.click()
    await page.getByText(/Text selected/).waitFor()
    assert.ok(
      await entry.evaluate(
        (el: HTMLTextAreaElement) => el.selectionStart === 0 && el.selectionEnd === el.value.length,
      ),
    )
    await page.getByLabel('Close citation').click()
    const input = page.getByLabel('Search papers')
    await page.keyboard.press('/')
    assert(await input.evaluate((el) => document.activeElement === el))
    await input.fill('EmoPilot')
    assert.equal(await page.locator('article').count(), 1)
    await page.getByText('Abstract', { exact: true }).click()
    assert.ok((await page.locator('.abstract').innerText()).length > 80)
    await input.fill('nothing_should_match')
    await page.getByText('Clear search and filters').click()
    await page.getByLabel('Sort by date').selectOption({ label: 'Oldest first' })
    await page.getByLabel('Next page').click()
    assert(new URL(page.url()).searchParams.get('page') === '2')
    await page.reload()
    await page.getByRole('button', { name: '2', exact: true }).waitFor()
    assert.equal(await page.locator('[aria-current]').innerText(), '2')
    if (width <= 800) await page.locator('.filter').click()
    await page.locator('aside input[value=Curated]').check()
    await page.getByLabel('Find tags').fill('emotion')
    await page.locator('aside input[value=emotion]').check()
    await page.getByLabel('Find tags').fill('zero-shot')
    await page.locator('aside input[value=zero-shot]').check()
    await page.getByText('AND', { exact: true }).click()
    await page.locator('aside input[value=Demo]').check()
    if (width <= 800) await page.locator('.apply').click()
    const rows = await page.locator('article').allInnerTexts()
    assert(
      rows.length &&
        rows.every(
          (r) =>
            r.includes('#emotion') &&
            r.includes('#zero-shot') &&
            r.includes('Curated') &&
            r.includes('Demo'),
        ),
    )
    await page.reload()
    await page.locator('article').first().waitFor()
    assert.deepEqual(await page.locator('article').allInnerTexts(), rows)
    assert.deepEqual(errors, [])
    console.log('Browser checks passed:', width, tmpdir())
    await page.close()
  }
} finally {
  await browser.close()
  await server.close()
}

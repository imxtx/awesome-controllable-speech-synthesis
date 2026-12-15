import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { parseCitation, parseReadme } from '../scripts/parse-readme'
import { dateRange, discover, parseFeed } from '../scripts/fetch-arxiv'
import { classify, relevant } from '../scripts/classify'
import { keys, merge, validate } from '../scripts/merge-papers'
import type { Paper, Library } from '../src/paper'
import { countTags, readFilters, searchText } from '../src/composables/library'

const now = new Date('2026-12-15T01:17:00Z')
const xml =
  '<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"><opensearch:totalResults>1</opensearch:totalResults><entry><id>https://arxiv.org/abs/2612.12345v3</id><published>2026-12-02T01:00:00Z</published><title>Emotion &amp; Prosody in Text-to-Speech</title><summary>A speech benchmark</summary><author><name>Anne Smith</name></author></entry></feed>'
const automatic = parseFeed(xml).papers[0]
const markdown = process.env.README_PATH
  ? readFileSync(process.env.README_PATH, 'utf8')
  : execFileSync('git', ['show', 'main:README.md'], { encoding: 'utf8' })
test('Uses the same survey BibTeX on the website and in the README', () => {
  const snapshot: Library = JSON.parse(readFileSync('data/papers.json', 'utf8'))
  const bibtex = parseCitation(markdown)
  assert.equal(snapshot.citation, bibtex)
  assert.ok(bibtex.startsWith('@inproceedings{xie-etal-2025-towards,'))
  assert.ok(bibtex.includes('10.18653/v1/2025.emnlp-main.40'))
  assert.ok(!bibtex.includes('&#x20;'))
  assert.throws(() => parseCitation('## Citation\nMissing entry'))
})
test('Imports the full README including old records, retaining links and tags', () => {
  const rows = parseReadme(markdown)
  validate(rows)
  const papers = merge(rows)
  assert.equal(
    rows.length,
    markdown
      .split('## Follow-up Papers')[1]
      .split('\n## ')[0]
      .split(/\r?\n/)
      .filter((l) => /^[*-] /.test(l)).length,
  )
  assert.ok(papers.length >= 370)
  assert.ok(countTags(papers).length >= 170)
  assert.ok(papers.some((p) => p.title.startsWith('JoyVoice') && p.date === '2025-12'))
  assert.ok(papers.some((p) => p.title.startsWith('Koel-TTS') && p.authors.startsWith('Shehzeen')))
  assert.ok(papers.some((p) => p.title.startsWith('M³PDB')))
  const merged = papers.find((p) => p.arxiv === '2602.15675')!
  assert.ok(merged.venue.includes('Workshop'))
  for (const k of ['Paper', 'Code', 'Dataset']) assert.ok(merged.links.some((l) => l.label === k))
  assert.ok(papers.find((p) => p.arxiv === '2602.00560')!.links.some((l) => l.label === 'Demo'))
  assert.throws(() => parseReadme('## Follow-up Papers\n* malformed'))
})
test('Atom metadata and date windows use first submission and UTC', () => {
  assert.equal(automatic.arxiv, '2612.12345')
  assert.equal(automatic.date, '2026-12-02')
  assert.equal(automatic.title, 'Emotion & Prosody in Text-to-Speech')
  assert.equal(dateRange(now), 'submittedDate:[202611150117 TO 202612150117]')
  assert.equal(dateRange(now, '2026-12-10T01:17:00Z'), 'submittedDate:[202612030117 TO 202612150117]')
  assert.throws(() => parseFeed('<html>error</html>'))
  assert.throws(() => parseFeed('<feed>'))
})
test('Reject partial pages and outages instead of accepting an empty snapshot', async () => {
  await assert.rejects(discover(now, undefined, async () => ({ total: 0, papers: [] })))
  await assert.rejects(
    discover(now, undefined, async (p) => {
      if (p.start === '0') return { papers: [automatic], total: 2 }
      throw Error('503')
    }),
    /503/,
  )
  const result = await discover(now, undefined, async () => parseFeed(xml))
  assert.equal(result.length, 1)
})
test('Curated version wins across DOI, preprint and title aliases', () => {
  const manual: Paper = {
    ...automatic,
    source: 'Curated',
    venue: 'Conference',
    date: '2026-12',
    tags: ['control'],
    abstract: undefined,
    doi: '10.5555/abc',
  }
  const alias = { ...automatic, arxiv: undefined, doi: '10.5555/ABC', title: 'Published version' }
  for (const items of [
    [automatic, alias, manual],
    [manual, alias, automatic],
  ]) {
    const result = merge(items)
    assert.equal(result.length, 1)
    assert.equal(result[0].source, 'Curated')
    assert.deepEqual(result[0].tags, ['control'])
    assert.equal(result[0].abstract, automatic.abstract)
  }
  assert.equal(
    merge([automatic, { ...automatic, arxiv: undefined, title: 'Emotion Prosody in text to speech' }])
      .length,
    1,
  )
})
test('Classifier requires a speech context and prioritizes title cues', () => {
  assert(relevant('Wave: A neural vocoder', ''))
  assert(relevant('Text-to-Speech datasets', ''))
  assert(!relevant('TTS in genetics', 'Molecular biology'))
  assert(!relevant('Efficient ASR for dysarthric speech', 'We use TTS as one baseline'))
  assert.deepEqual(classify('Zero-shot emotional TTS', 'flow matching'), [
    'zero-shot',
    'emotion',
    'flow-matching',
  ])
})
test('Snapshot is valid and repeat merges do not add papers', () => {
  const data: Library = JSON.parse(readFileSync('data/papers.json', 'utf8'))
  validate(data.papers)
  const result = merge([...data.papers, ...data.papers])
  assert.equal(result.length, data.papers.length)
  assert.deepEqual(result.map(keys), data.papers.map(keys))
  assert.throws(() =>
    validate([{ ...automatic, links: [{ label: 'Demo', url: 'javascript:void(0)' }] }]),
  )
})
test('Query roundtrip and normalization', () => {
  const filters = readFilters('?tag=emotion&tag=emotion&tag=zero-shot&match=all&page=-5')
  assert.deepEqual(filters.tags, ['emotion', 'zero-shot'])
  assert.equal(filters.page, 1)
  assert.equal(searchText('Éva Zero-Shot'), 'eva zero shot')
})

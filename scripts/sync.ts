import { readFileSync, writeFileSync, existsSync, renameSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { parseCitation, parseReadme } from './parse-readme'
import { keys, merge, validate } from './merge-papers'
import { discover, request } from './fetch-arxiv'
import type { Library, Paper } from '../src/paper'
import exclude from '../data/exclude.json'

const file = 'data/papers.json'
const old: Pick<Library, 'papers' | 'updated' | 'lastSync'> = existsSync(file)
  ? JSON.parse(readFileSync(file, 'utf8'))
  : { updated: '', papers: [] }
const now = new Date(),
  updated = now.toISOString()
const markdown = process.env.README_PATH
  ? readFileSync(process.env.README_PATH, 'utf8')
  : execFileSync('git', ['show', 'main:README.md'], { encoding: 'utf8' })
const citation = parseCitation(markdown)
const curated = parseReadme(markdown)
validate(curated)
const cache = new Map(old.papers.flatMap((p) => keys(p).map((k) => [k, p] as const)))
const blocked = new Set<string>(exclude)
let lastSync = old.lastSync
let incoming: Paper[] = []
const offline = process.argv.includes('--offline')
if (!offline) {
  try {
    incoming = await discover(now, lastSync)
    if (incoming.length) validate(incoming)
    lastSync = updated
  } catch (error) {
    console.warn(
      '::warning::Discovery failed. Keeping previous arXiv data.',
      String(error).slice(0, 250),
    )
    incoming = []
  }
}
const allowed = (p: Paper) => !keys(p).some((k) => blocked.has(k))
const automatic = [...incoming, ...old.papers.filter((p) => p.source === 'Auto-added')].filter(allowed)
const papers = merge([...curated, ...automatic])
for (const p of papers) {
  const prev = keys(p)
    .map((k) => cache.get(k))
    .find(Boolean)
  if (prev) {
    p.added = prev.added
    if (!p.arxiv || prev.arxiv === p.arxiv) {
      p.arxiv ||= prev.arxiv
      p.doi ||= prev.doi
      p.abstract ||= prev.abstract
      if (
        p.venue === 'arXiv' &&
        (prev.date.startsWith(p.date) || (prev.date.length === 10 && prev.arxiv === p.arxiv))
      )
        p.date = prev.date
    }
  } else if (old.papers.length || p.source === 'Auto-added') p.added = updated
}
const missing = papers.filter(
  (p) => p.arxiv && (!p.abstract || (p.venue === 'arXiv' && p.date.length < 10)),
)
if (!offline)
  for (let i = 0; i < missing.length; i += 40) {
    const batch = missing.slice(i, i + 40)
    try {
      const feed = await request({
        id_list: batch.map((p) => p.arxiv).join(','),
        max_results: String(batch.length),
      })
      for (const p of batch) {
        const meta = feed.papers.find((m) => m.arxiv === p.arxiv)
        if (!meta) continue
        p.abstract = meta.abstract
        p.doi ||= meta.doi
        if (p.venue === 'arXiv') p.date = meta.date
      }
      console.log('Metadata', i + batch.length, '/', missing.length)
    } catch (error) {
      console.warn('::warning::Metadata unavailable. Will retry next run.', String(error).slice(0, 160))
      break
    }
  }
const output = merge(papers)
validate(output)
const manual = output.filter((p) => p.source === 'Curated').length
if (manual < old.papers.filter((p) => p.source === 'Curated').length * 0.9)
  throw Error('Unexpected drop in curated count')
console.log({
  rows: curated.length,
  manual,
  total: output.length,
  tags: new Set(output.flatMap((p) => p.tags)).size,
  abstracts: output.filter((p) => p.abstract).length,
  lastSync,
})
const unchanged = JSON.stringify(output) === JSON.stringify(old.papers)
const library: Library = {
  updated: unchanged ? old.updated : updated,
  lastSync,
  citation,
  papers: output,
}
writeFileSync(file + '.tmp', JSON.stringify(library, null, 2) + '\n')
renameSync(file + '.tmp', file)

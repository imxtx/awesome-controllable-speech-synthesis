import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { setTimeout as delay } from 'node:timers/promises'
import { XMLParser, XMLValidator } from 'fast-xml-parser'
import type { Paper } from '../src/paper'
import { classify, relevant } from './classify'
import { arxivLink } from './parse-readme'

const parser = new XMLParser({
  removeNSPrefix: true,
  parseTagValue: false,
  isArray: (key) => key === 'entry' || key === 'author',
})
type Entry = {
  id: string
  title: string
  published: string
  summary: string
  author: { name: string }[]
  doi?: string
}
export function parseFeed(xml: string) {
  if (XMLValidator.validate(xml) !== true) throw Error('Invalid Atom XML')
  const feed = parser.parse(xml).feed
  const total = Number(feed?.totalResults)
  if (!Number.isInteger(total) || total < 0) throw Error('Missing arXiv count')
  const clean = (s: string) => s.replace(/\s+/g, ' ').trim()
  const papers: Paper[] = (feed.entry ?? []).map((entry: Entry): Paper => {
    const arxiv = entry.id.match(/\/abs\/(\d{4}\.\d{4,5})/)?.[1]
    if (!arxiv) throw Error('arXiv rejected request: ' + entry.summary)
    const title = clean(entry.title),
      abstract = clean(entry.summary)
    return {
      arxiv,
      title,
      abstract,
      doi: entry.doi?.toLowerCase(),
      date: entry.published.slice(0, 10),
      authors: entry.author.map((a) => a.name).join(', '),
      source: 'Auto-added',
      venue: 'arXiv',
      tags: classify(title, abstract),
      links: [arxivLink(arxiv)],
    }
  })
  if (total > 0 && !papers.length) throw Error('Incomplete arXiv page')
  return { papers, total }
}
let nextRequest = 0
export async function request(params: Record<string, string>) {
  const url = 'https://export.arxiv.org/api/query?' + new URLSearchParams(params)
  for (let attempt = 0; ; attempt++) {
    await delay(Math.max(nextRequest - Date.now(), 0))
    try {
      const { stdout } = await promisify(execFile)(
        'curl',
        [
          '-fsS',
          '--max-time',
          '55',
          '--user-agent',
          'ControllableSpeechLibrary/1.0 (+https://github.com/imxtx/awesome-controllable-speech-synthesis)',
          url,
        ],
        { maxBuffer: 16 * 1024 * 1024 },
      )
      return parseFeed(stdout)
    } catch (err) {
      if (attempt >= 2) throw err
      console.warn('Retrying arXiv', String(err).slice(0, 200))
      await delay(5000 * 2 ** attempt)
    } finally {
      nextRequest = Date.now() + 3200
    }
  }
}
export function dateRange(now: Date, last?: string) {
  const from = (last ? Date.parse(last) : now.valueOf()) - (last ? 7 : 30) * 86400000
  const stamp = (date: Date) => date.toISOString().replace(/\D/g, '').slice(0, 12)
  return 'submittedDate:[' + stamp(new Date(from)) + ' TO ' + stamp(now) + ']'
}
export async function discover(now: Date, last?: string, fetchPage = request) {
  const search_query =
    '(cat:cs.SD OR cat:eess.AS OR ti:"text to speech" OR ti:"speech synthesis" OR ti:TTS OR ti:"voice cloning") AND ' +
    dateRange(now, last)
  const results: Paper[] = []
  for (let start = 0; ;) {
    const { papers, total } = await fetchPage({
      search_query,
      start: String(start),
      max_results: '100',
      sortBy: 'submittedDate',
      sortOrder: 'descending',
    })
    if (!total) throw Error('Empty monthly/weekly speech feed, retaining sync cursor')
    results.push(...papers.filter((p) => relevant(p.title, p.abstract!)))
    start += papers.length
    console.log('arXiv', start, '/', total, 'matched', results.length)
    if (start >= total) return results
    if (start > 30000) throw Error('arXiv result limit exceeded')
  }
}

import type { Paper } from '../src/paper'
export function keys(p: Paper) {
  return [
    p.arxiv,
    p.doi?.toLowerCase(),
    p.title
      .normalize('NFKC')
      .toLowerCase()
      .replace(/[^\p{L}\p{N}]/gu, ''),
  ].filter((s): s is string => !!s)
}
export function combine(a: Paper, b: Paper): Paper {
  // Keep the manual citation, and prefer a published venue over a preprint.
  if (
    (b.source === 'Curated' && a.source !== 'Curated') ||
    (a.source === b.source && a.venue === 'arXiv' && b.venue !== 'arXiv')
  )
    return combine(b, a)
  const p = { ...a }
  if (a.source === b.source) p.tags = [...new Set([...a.tags, ...b.tags])]
  if ((!a.date.includes('-') || b.date.startsWith(a.date)) && b.date.length > a.date.length)
    p.date = b.date
  p.links = [...new Map([...b.links, ...a.links].map((l) => [l.url, l])).values()]
  p.arxiv ||= b.arxiv
  p.doi ||= b.doi
  p.abstract ||= b.abstract
  p.added = [a.added, b.added].filter(Boolean).sort()[0]
  return p
}
export function merge(rows: Paper[]) {
  const index = new Map<string, number>(),
    groups = new Map<number, Paper>()
  rows.forEach((row, i) => {
    const ids = new Set(
      keys(row)
        .map((k) => index.get(k))
        .filter((id): id is number => id != null),
    )
    const id = ids.size ? Math.min(...ids) : i
    let result = row
    for (const other of ids) {
      result = combine(groups.get(other)!, result)
      groups.delete(other)
      if (other !== id) for (const [k, n] of index) if (n === other) index.set(k, id)
    }
    for (const k of keys(row)) index.set(k, id)
    groups.set(id, result)
  })
  return [...groups.entries()].sort(([a], [b]) => a - b).map(([, p]) => p)
}
export function validate(papers: Paper[]) {
  if (!papers.length) throw Error('Empty library')
  for (const p of papers) {
    if (
      !p.title ||
      !p.authors ||
      !p.tags.length ||
      !/^20\d\d(?:-(?:0[1-9]|1[012])(?:-\d\d)?)?$/.test(p.date) ||
      p.links.some((l) => !/^https?:$/.test(new URL(l.url).protocol))
    )
      throw Error('Invalid record: ' + JSON.stringify(p))
  }
}

export type Resource = { label: string; url: string }
export type Paper = {
  title: string
  authors: string
  date: string
  venue: string
  tags: string[]
  links: Resource[]
  source: 'Curated' | 'Auto-added'
  arxiv?: string
  doi?: string
  abstract?: string
  added?: string
}
export type Library = { updated: string; lastSync?: string; citation: string; papers: Paper[] }
export function paperKey(p: Paper) {
  return p.arxiv || p.doi || p.title
}
export const resources = ['Code', 'Demo', 'Dataset', 'Model']
export function hasResource(label: string, kind: string) {
  return (
    !/planned|coming soon/i.test(label) &&
    (kind === 'Dataset' ? /data/i.test(label) : label.toLowerCase().includes(kind.toLowerCase()))
  )
}

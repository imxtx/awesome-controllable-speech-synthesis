import { computed, reactive, watch } from 'vue'
import { hasResource, resources, type Paper } from '../paper'
export const pageSize = 20
export const sources = ['Curated', 'Auto-added']
export function searchText(s: string) {
  return s
    .normalize('NFKD')
    .replace(/\p{M}/gu, '')
    .toLowerCase()
    .replace(/[-‐–—]/g, ' ')
}
export function countTags(papers: Paper[]) {
  const map = new Map<string, number>()
  for (const p of papers) for (const tag of p.tags) map.set(tag, (map.get(tag) ?? 0) + 1)
  return [...map].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
}
export function readFilters(query: string) {
  const url = new URLSearchParams(query)
  const list = (k: string) => [...new Set(url.getAll(k))]
  return {
    q: url.get('q') || '',
    tags: list('tag'),
    years: list('year'),
    source: list('source').filter((x) => sources.includes(x)),
    links: list('has').filter((x) => resources.includes(x)),
    all: url.get('match') === 'all',
    oldest: url.get('sort') === 'oldest',
    page: Math.max(1, parseInt(url.get('page') || '1') || 1),
  }
}
export function useLibrary(papers: Paper[]) {
  const index = papers.map((p) => ({
    p,
    text: searchText([p.title, p.authors, p.venue, p.abstract, p.arxiv, p.doi, ...p.tags].join(' ')),
  }))
  const state = reactive(readFilters(location.search))
  const matches = computed(() => {
    const terms = searchText(state.q).trim().split(/\s+/)
    return index
      .filter(
        ({ p, text }) =>
          (!state.source.length || state.source.includes(p.source)) &&
          (!state.years.length || state.years.includes(p.date.slice(0, 4))) &&
          (!state.tags.length ||
            state.tags[state.all ? 'every' : 'some']((tag) => p.tags.includes(tag))) &&
          state.links.every((k) => p.links.some((l) => hasResource(l.label, k))) &&
          terms.every((term) => text.includes(term)),
      )
      .map(({ p }) => p)
      .sort((a, b) => (state.oldest ? 1 : -1) * a.date.localeCompare(b.date))
  })
  const pages = computed(() => Math.max(1, Math.ceil(matches.value.length / pageSize)))
  const current = computed(() => matches.value.slice((state.page - 1) * pageSize, state.page * pageSize))
  state.page = Math.min(state.page, pages.value)
  const filters = computed(() => [...state.source, ...state.years, ...state.tags, ...state.links])
  const clear = () => Object.assign(state, readFilters(''))
  function toggle(tag: string) {
    state.tags = state.tags.includes(tag) ? state.tags.filter((t) => t !== tag) : [...state.tags, tag]
  }
  watch(
    () => [...filters.value, state.q, state.all, state.oldest],
    () => (state.page = 1),
    { flush: 'sync' },
  )
  watch(
    state,
    () => {
      const u = new URLSearchParams()
      if (state.q) u.set('q', state.q)
      for (const [key, values] of Object.entries({
        tag: state.tags,
        source: state.source,
        year: state.years,
        has: state.links,
      }))
        for (const v of values) u.append(key, v)
      if (state.oldest) u.set('sort', 'oldest')
      if (state.all) u.set('match', 'all')
      if (state.page > 1) u.set('page', String(state.page))
      history.replaceState(null, '', location.pathname + (u.size ? '?' + u : ''))
    },
    { immediate: true },
  )
  return { state, matches, pages, current, filters, clear, toggle }
}
export function dateLabel(date: string) {
  if (date.length === 4) return date
  return new Date(date).toLocaleDateString('en-US', {
    month: 'short',
    year: 'numeric',
    day: date.length === 7 ? undefined : 'numeric',
    timeZone: 'UTC',
  })
}

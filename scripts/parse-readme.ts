import type { Paper } from '../src/paper'
export const arxivLink = (id: string) => ({ label: 'Paper', url: 'https://arxiv.org/abs/' + id })

export function parseCitation(markdown: string): string {
  const section = markdown.split(/^## Citation\s*$/m)[1]?.split(/^## /m)[0]
  const bibtex = section?.match(/^```bibtex\r?\n([\s\S]+?)\r?\n```/m)?.[1].trim()
  if (!bibtex?.startsWith('@inproceedings{') || !bibtex.endsWith('}')) {
    throw Error('Expected a BibTeX entry under the README Citation heading')
  }
  return bibtex
}

function citationParts(text: string) {
  const quoted = text.match(/^(.+?)\s+["“](.+)["”]\s*(.*)$/)
  if (quoted) return quoted.slice(1)

  const parts = text.match(
    /^(.+?)(?: \(?20\d\d\)?\. | (?=MTC-VC:|REA-TTS:))(.+?)\. (EMNLP .+|arXiv preprint .+|SIViP .+|J\. Shanghai .+)$/,
  )
  if (parts) return parts.slice(1)
  throw Error('Unrecognized citation: ' + text)
}
export function parseReadme(markdown: string): Paper[] {
  const section = markdown.split(/^## Follow-up Papers.*$/m)[1]?.split(/^## /m)[0]
  if (!section) throw Error('Follow-up Papers missing')
  const papers: Paper[] = []
  let month = ''
  for (const line of section.split(/\r?\n/)) {
    if (!line.trim()) continue
    if (line.startsWith('### ')) {
      month = line.slice(4).trim()
      continue
    }
    if (!/^[*-] /.test(line)) throw Error('Unexpected README line: ' + line)
    const date =
      month.length === 7
        ? month
        : line
            .match(/\[(20\d\d)\.(\d\d)\]/)
            ?.slice(1)
            .join('-') || month
    const tags = Array.from(
      line.matchAll(/!\[tag\]\(https:\/\/img\.shields\.io\/badge\/(.+?)-[\w%]+\)/gi),
      (m) => decodeURIComponent(m[1]).replace(/^#/, '').replaceAll('--', '-').toLowerCase(),
    )
    const links = Array.from(line.matchAll(/(?<!!)\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g), (m) => ({
      label: m[1],
      url: m[2],
    }))
    const arxiv = line.match(/arxiv(?::|\.org\/(?:abs|pdf)\/)\s*(\d{4}\.\d{4,5})/i)?.[1]
    const doi = line
      .match(/(?:doi\.org\/|\/doi\/(?:full\/|abs\/)?|doi:\s*)(10\.\d{4,9}\/[^\s)]+)/i)?.[1]
      .toLowerCase()
    if (arxiv && !links.some((l) => l.label === 'Paper')) links.unshift(arxivLink(arxiv))
    const citation = line
      .slice(2)
      .split(/\s+!?\[/)[0]
      .trim()
    const [authors, title, venue] = citationParts(citation)
    papers.push({
      title: title.replace(/\.$/, '').replace(/\$\\text \{M\}\^ 3\\text \{PDB\} \$/, 'M³PDB'),
      authors,
      venue: venue.replace(/\.$/, '').replace(/^arXiv preprint.*/i, 'arXiv'),
      date: /^\d{4}-\d{2}$/.test(date) ? date : date.slice(0, 4),
      tags,
      links,
      arxiv,
      doi,
      source: 'Curated',
    })
  }
  if (!papers.length) throw Error('No papers found')
  return papers
}

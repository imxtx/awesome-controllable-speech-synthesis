<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted } from 'vue'
import {
  Search,
  ArrowUpRight,
  ChevronDown,
  Tags,
  BookOpen,
  SlidersHorizontal,
  ArrowDownUp,
  ChevronRight,
  ChevronLeft,
  X,
  FileText,
  PlusCircle,
  RefreshCw,
  SearchX,
  Menu,
} from 'lucide-vue-next'
import Wave from './components/Wave.vue'
import PaperRow from './components/PaperRow.vue'
import CitationDialog from './components/CitationDialog.vue'

import { paperKey, resources, type Library } from './paper'
import { countTags, useLibrary, sources, dateLabel } from './composables/library'

const repo = 'https://github.com/imxtx/awesome-controllable-speech-synthesis'
const navLinks = [
  ['Non-autoregressive TTS', 'non-autoregressive-controllable-tts'],
  ['Autoregressive TTS', 'autoregressive-controllable-tts'],
  ['Datasets', 'datsets'],
  ['Evaluation', 'evaluation'],
]
const { data } = defineProps<{ data: Library }>()
const papers = data.papers
const { state, matches, pages, current, filters, clear, toggle } = useLibrary(papers)
const years = [...new Set(papers.map((p) => p.date.slice(0, 4)))].sort().reverse()
const tags = countTags(papers)
const week = new Date()
week.setUTCHours(0, 0, 0, 0)
week.setUTCDate(week.getUTCDate() - ((week.getUTCDay() + 6) % 7))
const newCount = papers.filter((p) => p.added && Date.parse(p.added) >= week.valueOf()).length
const search = ref<HTMLInputElement>()
const menu = ref<HTMLDetailsElement>()
const drawer = ref<HTMLDialogElement>()
const top = ref<HTMLElement>()
const mobile = ref(false)
const allTags = ref(false)
const tagSearch = ref('')
const shown = computed(() =>
  tags
    .filter(([k]) => k.includes(tagSearch.value.toLowerCase().replace(/^#/, '')))
    .slice(0, allTags.value || tagSearch.value ? undefined : 8),
)
const numbers = computed(() =>
  Array.from({ length: pages.value }, (_, i) => i + 1).filter(
    (n) => n === 1 || n === pages.value || Math.abs(n - state.page) <= 1,
  ),
)
function go(page: number) {
  state.page = page
  top.value?.scrollIntoView()
}
function reset() {
  clear()
  tagSearch.value = ''
  allTags.value = false
}
function key(e: KeyboardEvent) {
  if (e.key === 'Escape') menu.value!.open = false
  if (
    e.key === '/' &&
    !(e.target instanceof HTMLInputElement) &&
    !document.querySelector('dialog[open]') &&
    !e.ctrlKey &&
    !e.metaKey
  ) {
    e.preventDefault()
    search.value?.focus()
  }
}
function closeMenu(e: MouseEvent) {
  if (!menu.value!.contains(e.target as Node)) menu.value!.open = false
}
const media = matchMedia('(max-width: 800px)')
function resize() {
  mobile.value = media.matches
  if (!mobile.value) drawer.value?.close()
}
onMounted(() => {
  resize()
  media.addEventListener('change', resize)
  document.addEventListener('keydown', key)
  document.addEventListener('click', closeMenu)
})
onUnmounted(() => {
  media.removeEventListener('change', resize)
  document.removeEventListener('keydown', key)
  document.removeEventListener('click', closeMenu)
})
</script>
<template>
  <header>
    <nav class="wrap">
      <a class="brand" href="./" aria-label="Speech Synthesis home"
        ><img src="/wave.svg" alt="" width="36" />Speech Synthesis</a
      >
      <a href="https://aclanthology.org/2025.emnlp-main.40/" target="_blank" rel="noopener"
        ><BookOpen />Survey<ArrowUpRight class="ext"
      /></a>
      <CitationDialog :bibtex="data.citation" />
      <details ref="menu">
        <summary aria-label="Resources">
          <Menu class="resources-icon" /><span>Resources</span><ChevronDown />
        </summary>
        <div class="menu">
          <a
            v-for="[name, id] of navLinks"
            :key="id"
            :href="repo + '#' + id"
            target="_blank"
            rel="noopener"
            @click="menu!.open = false"
            >{{ name }} <ArrowUpRight
          /></a>
        </div>
      </details>
      <a class="gh" :href="repo" target="_blank" rel="noopener" aria-label="GitHub"
        ><svg viewBox="0 0 24 24" fill="currentColor">
          <path
            d="M12 .6a11.7 11.7 0 0 0-3.7 22.8c.6.1.8-.3.8-.6v-2.3c-3.3.7-4-1.4-4-1.4-.5-1.4-1.3-1.8-1.3-1.8-1.1-.7.1-.7.1-.7 1.2.1 1.8 1.2 1.8 1.2 1 1.9 2.8 1.4 3.5 1.1.1-.8.4-1.3.7-1.6-2.6-.3-5.4-1.3-5.4-5.8 0-1.3.5-2.4 1.3-3.2-.2-.4-.6-1.6.1-3.2 0 0 1-.3 3.3 1.2a11.4 11.4 0 0 1 6 0c2.3-1.5 3.3-1.2 3.3-1.2.7 1.6.3 2.8.1 3.2.8.8 1.3 1.9 1.3 3.2 0 4.5-2.8 5.5-5.4 5.8.4.4.8 1.1.8 2.2v3.3c0 .3.2.7.8.6A11.7 11.7 0 0 0 12 .6Z"
          /></svg
        ><span>GitHub</span></a
      >
    </nav>
  </header>
  <main>
    <section class="hero">
      <div class="wrap">
        <Wave />
        <h1>Awesome Controllable<br /><span>Speech Synthesis</span></h1>
        <p>Explore curated research and daily arXiv additions in text-to-speech.</p>
        <div class="stats">
          <span
            ><FileText /><b>{{ papers.length }}</b> papers</span
          ><span
            ><Tags /><b>{{ tags.length }}</b> tags</span
          >
          <span
            ><PlusCircle /><b>{{ newCount }}</b> this week</span
          >
          <span :title="data.lastSync || data.updated"
            ><RefreshCw />{{ data.lastSync ? 'arXiv synced' : 'Updated' }}
            {{ dateLabel(data.lastSync || data.updated) }}</span
          >
        </div>
        <label class="search"
          ><Search /><input
            ref="search"
            v-model="state.q"
            aria-label="Search papers"
            placeholder="Search titles, authors, abstracts, or tags…"
            type="search"
          /><kbd>/</kbd></label
        >
      </div>
    </section>
    <div class="wrap layout" ref="top">
      <dialog ref="drawer" aria-label="Filters" @click.self="drawer?.close()">
        <div id="panel"></div>
        <button class="apply" @click="drawer?.close()">Show {{ matches.length }} papers</button>
      </dialog>
      <Teleport defer to="#panel" :disabled="!mobile">
        <aside>
          <div class="head">
            <h2><SlidersHorizontal />Filters</h2>
            <button class="reset" @click="reset">Reset</button
            ><button class="mobile" aria-label="Close filters" @click="drawer?.close()"><X /></button>
          </div>
          <fieldset>
            <legend>Source</legend>
            <label v-for="source in sources" :key="source"
              ><input type="checkbox" v-model="state.source" :value="source" />{{ source
              }}<small>{{ papers.filter((p) => p.source === source).length }}</small></label
            >
          </fieldset>
          <fieldset>
            <legend>Year</legend>
            <label v-for="year in years" :key="year"
              ><input type="checkbox" v-model="state.years" :value="year" />{{ year
              }}<small>{{ papers.filter((p) => p.date.startsWith(year)).length }}</small></label
            >
          </fieldset>
          <fieldset>
            <legend>
              Tags
              <span class="mode"
                ><button
                  v-for="m of ['OR', 'AND']"
                  :key="m"
                  :aria-pressed="state.all === (m === 'AND')"
                  @click="state.all = m === 'AND'"
                >
                  {{ m }}
                </button></span
              >
            </legend>
            <label class="find"
              ><Search /><input
                type="search"
                aria-label="Find tags"
                placeholder="Find tags…"
                v-model.trim="tagSearch"
            /></label>
            <div class="taglist">
              <label v-for="[name, count] of shown" :key="name"
                ><input type="checkbox" v-model="state.tags" :value="name" />{{ name
                }}<small>{{ count }}</small></label
              >
              <p v-if="!shown.length">No matching tags</p>
            </div>
            <button v-if="!tagSearch" class="more" @click="allTags = !allTags">
              {{ allTags ? 'Show fewer' : 'Show all ' + tags.length + ' tags' }} <ChevronDown />
            </button>
          </fieldset>
          <fieldset>
            <legend>Resources</legend>
            <label v-for="r in resources" :key="r"
              ><input type="checkbox" v-model="state.links" :value="r" />Has {{ r }}</label
            >
          </fieldset>
        </aside>
      </Teleport>
      <section class="list" aria-label="Results">
        <div class="head">
          <h2 aria-live="polite">
            {{ matches.length }} {{ matches.length === 1 ? 'paper' : 'papers' }}
          </h2>
          <button class="mobile filter" @click="drawer?.showModal()">
            <SlidersHorizontal /> Filters{{ filters.length ? ' (' + filters.length + ')' : '' }}
          </button>
          <label class="sort"
            ><ArrowDownUp /><select v-model="state.oldest" aria-label="Sort by date">
              <option :value="false">Newest first</option>
              <option :value="true">Oldest first</option></select
            ><ChevronDown
          /></label>
        </div>
        <div v-if="filters.length" class="applied">
          <button
            v-for="f of filters"
            :key="f"
            @click="
              state.tags.includes(f)
                ? toggle(f)
                : state.source.includes(f)
                  ? (state.source = state.source.filter((x) => x !== f))
                  : state.years.includes(f)
                    ? (state.years = state.years.filter((x) => x !== f))
                    : (state.links = state.links.filter((x) => x !== f))
            "
          >
            {{ f }} <X /></button
          ><button @click="reset">Clear all</button>
        </div>
        <PaperRow
          v-for="paper in current"
          :key="paperKey(paper)"
          :paper="paper"
          :active="state.tags"
          @toggle="toggle"
        />
        <div class="empty" v-if="!current.length">
          <SearchX />
          <h3>No matching papers</h3>
          <button @click="reset">Clear search and filters</button>
        </div>
        <nav class="pager" v-if="pages > 1" aria-label="Pagination">
          <button aria-label="Previous page" :disabled="state.page <= 1" @click="go(state.page - 1)">
            <ChevronLeft />
          </button>
          <template v-for="(n, i) of numbers" :key="n"
            ><span v-if="numbers[i - 1] < n - 1">…</span
            ><button :aria-current="state.page === n ? 'page' : undefined" @click="go(n)">
              {{ n }}
            </button></template
          >
          <button aria-label="Next page" :disabled="state.page >= pages" @click="go(state.page + 1)">
            <ChevronRight />
          </button>
        </nav>
      </section>
    </div>
  </main>
  <footer class="wrap">
    Curated from <a :href="repo">GitHub</a> · Automatic additions from
    <a href="https://arxiv.org/">arXiv</a> may include classification errors.
    <a :href="repo + '/issues'">Report an issue ↗</a>
  </footer>
</template>

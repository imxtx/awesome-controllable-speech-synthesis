<script setup lang="ts">
import { ref, computed } from 'vue'
import {
  FileText,
  CodeXml,
  PlayCircle,
  Database,
  Box,
  Link2,
  ChevronDown,
  CalendarDays,
  Sparkles,
  BadgeCheck,
  ArrowUpRight,
} from 'lucide-vue-next'
import type { Paper } from '../paper'
import { dateLabel } from '../composables/library'
const props = defineProps<{ paper: Paper; active: string[] }>()
defineEmits<{ toggle: [tag: string] }>()
const expanded = ref(false)
const main = computed(() => props.paper.links.find((l) => /^(Paper|ACM)$/i.test(l.label))?.url)
const auto = computed(() => props.paper.source === 'Auto-added')
function icon(label: string) {
  return /paper|acm/i.test(label)
    ? FileText
    : /code/i.test(label)
      ? CodeXml
      : /demo/i.test(label)
        ? PlayCircle
        : /data/i.test(label)
          ? Database
          : /model/i.test(label)
            ? Box
            : Link2
}
function color(tag: string) {
  return [...tag].reduce((a, c) => a + c.charCodeAt(0), 0) % 6
}
</script>
<template>
  <article>
    <div class="meta">
      <span><CalendarDays />{{ dateLabel(paper.date) }}</span
      ><i /> <span class="venue" :title="paper.venue">{{ paper.venue }}</span>
      <span class="badge" :class="{ auto }"
        ><component :is="auto ? Sparkles : BadgeCheck" />{{ paper.source }}</span
      >
    </div>
    <h3>
      <a v-if="main" :href="main" target="_blank" rel="noopener">{{ paper.title }}</a
      ><template v-else>{{ paper.title }}</template>
    </h3>
    <p class="authors">{{ paper.authors }}</p>
    <div class="pills">
      <button
        v-for="tag in paper.tags"
        :key="tag"
        :class="'tag c' + color(tag)"
        :aria-pressed="active.includes(tag)"
        @click="$emit('toggle', tag)"
      >
        #{{ tag }}
      </button>
    </div>
    <div v-if="paper.links.length || paper.abstract" class="actions">
      <a v-for="link in paper.links" :key="link.url" :href="link.url" target="_blank" rel="noopener"
        ><component :is="icon(link.label)" />{{ link.label }}<ArrowUpRight class="ext"
      /></a>
      <button v-if="paper.abstract" :aria-expanded="expanded" @click="expanded = !expanded">
        Abstract <ChevronDown />
      </button>
    </div>
    <p v-if="expanded" class="abstract">{{ paper.abstract }}</p>
  </article>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { Check, Copy, Quote, X } from 'lucide-vue-next'

const { bibtex } = defineProps<{ bibtex: string }>()
const dialog = ref<HTMLDialogElement>()
const entry = ref<HTMLTextAreaElement>()
const status = ref<'idle' | 'copied' | 'manual'>('idle')

async function copyCitation() {
  try {
    await navigator.clipboard.writeText(bibtex)
    status.value = 'copied'
  } catch {
    entry.value?.focus()
    entry.value?.select()
    status.value = 'manual'
  }
}
</script>

<template>
  <button class="cite" aria-haspopup="dialog" @click="dialog?.showModal()"><Quote /> Cite This Survey</button>
  <dialog
    ref="dialog"
    class="citation"
    aria-labelledby="citation-heading"
    @click.self="dialog?.close()"
    @close="status = 'idle'"
  >
    <section>
      <div class="heading">
        <h2 id="citation-heading">Cite our survey</h2>
        <button aria-label="Close citation" @click="dialog?.close()"><X /></button>
      </div>
      <p>
        If you find our survey or paper library helpful in your research, please consider citing
        <a href="https://aclanthology.org/2025.emnlp-main.40/" target="_blank" rel="noopener"
          >Xie et al. (EMNLP 2025)</a
        >.
      </p>
      <textarea ref="entry" aria-label="BibTeX citation" readonly spellcheck="false" :value="bibtex" />
      <div class="controls">
        <span role="status">
          <template v-if="status === 'manual'">Text selected. Use your device’s Copy command.</template>
          <template v-else-if="status === 'copied'">Copied to clipboard.</template>
        </span>
        <button class="copy" @click="copyCitation">
          <Check v-if="status === 'copied'" /><Copy v-else /> Copy BibTeX
        </button>
      </div>
    </section>
  </dialog>
</template>

<style scoped>
.cite {
  flex-shrink: 0;
  white-space: nowrap;
  padding: 8px 15px;
  border-radius: 9px;
  background: #d9233b;
  color: white;
  font-weight: 680;
  box-shadow: 0 3px 8px #b6173026;
  transition: background-color 150ms ease;
}
.cite:hover {
  background: #b91830;
  color: white;
}
.cite:focus-visible {
  outline-color: #b91830;
}
.citation {
  margin: auto;
  width: min(790px, 94vw);
  height: fit-content;
  max-height: 94dvh;
  border-radius: 16px;
  box-shadow: 0 24px 80px #10193638;
}
section {
  padding: clamp(16px, 3vw, 28px);
}
.heading,
.controls {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
h2 {
  font-size: 22px;
}
.heading button {
  color: var(--muted);
  padding: 7px;
}
p {
  margin: 10px 0 18px;
  color: var(--muted);
}
p a {
  display: inline;
  color: var(--blue);
}
textarea {
  display: block;
  width: 100%;
  height: min(465px, 52dvh);
  padding: 14px;
  background: #f6f8fd;
  border: 1px solid var(--line);
  border-radius: 9px;
  font:
    13px/1.55 ui-monospace,
    Menlo,
    monospace;
  color: var(--ink);
  overflow-wrap: anywhere;
  resize: none;
}
.controls {
  margin-top: 18px;
  font-size: 13px;
  color: var(--muted);
}
.copy {
  flex-shrink: 0;
  background: var(--blue);
  color: white;
  border-radius: 8px;
  padding: 10px 14px;
  font-size: 14px;
}
.copy:hover {
  background: #313fb7;
  color: white;
}
@media (max-width: 800px) {
  .cite {
    padding: 8px 11px;
  }
  .cite svg {
    display: none;
  }
}
</style>

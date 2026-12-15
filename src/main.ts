import { createApp } from 'vue'
import '@fontsource-variable/inter'
import './styles/site.css'
import App from './App.vue'
import url from '../data/papers.json?url'
import type { Library } from './paper'
async function start() {
  try {
    const response = await fetch(url)
    if (!response.ok) throw Error('Library unavailable')
    const data: Library = await response.json()
    createApp(App, { data }).mount('#app')
  } catch (error) {
    console.error(error)
    const root = document.querySelector('#app')!
    root.textContent = 'Unable to load the paper library. '
    const retry = document.createElement('button')
    retry.textContent = 'Retry'
    retry.onclick = () => location.reload()
    root.append(retry)
  }
}
start()

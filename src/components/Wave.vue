<script setup lang="ts">
// Layered oscillations with an amplitude envelope that fades at the edges.
function wave(i: number) {
  const t = i / 47
  let points = ''
  for (let x = 0; x <= 720; x += 2) {
    const u = x / 720
    const envelope = Math.sin(Math.PI * u) ** 1.4
    const angle = 10.5 * u - 3.3 * t + 0.4
    const y = 125 + envelope * (79 * Math.sin(angle) + 28 * Math.sin(22 * u + 2.6 * t) + 48 * (t - 0.5))
    points += x + ',' + y.toFixed(2) + ' '
  }
  return points
}
const lines = Array.from({ length: 48 }, (_, i) => wave(i))
</script>
<template>
  <svg class="waves" viewBox="0 0 720 250" fill="none" aria-hidden="true">
    <defs>
      <linearGradient id="pulse">
        <stop stop-color="#3683ff" stop-opacity="0" />
        <stop offset=".23" stop-color="#36b9f8" />
        <stop offset=".49" stop-color="#4565ff" />
        <stop offset=".75" stop-color="#8e50fd" />
        <stop offset="1" stop-color="#b26aff" stop-opacity="0" />
      </linearGradient>
    </defs>
    <g stroke="url(#pulse)" stroke-width="1.15" opacity=".68">
      <polyline v-for="(line, i) in lines" :key="i" :points="line" />
    </g>
  </svg>
</template>

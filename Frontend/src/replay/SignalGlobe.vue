<script setup lang="ts">
defineProps<{ stamp: string }>()
// Decorative orthographic graticule. Coarse hand-drawn coastlines, no map service.
const land = [
  '-168,66 -154,71 -128,70 -121,73 -97,72 -80,75 -62,68 -79,60 -76,52 -62,59 -55,51 -65,46 -73,41 -80,33 -81,25 -85,30 -94,29 -98,21 -87,22 -89,17 -79,9 -82,8 -96,16 -105,20 -116,31 -125,48 -130,55 -146,60 -160,56',
  '-80,10 -72,12 -59,8 -51,2 -47,-3 -35,-6 -39,-15 -42,-22 -51,-28 -57,-38 -65,-44 -68,-55 -74,-48 -72,-29 -78,-15 -82,-4',
  '-74,78 -49,83 -20,81 -18,72 -42,60 -54,65 -56,74',
  '-17,15 -12,28 -6,36 11,37 24,32 33,31 41,14 51,11 44,1 41,-13 33,-27 25,-35 17,-34 12,-18 8,3 -8,5',
  '-9,36 -9,43 0,44 -5,49 10,54 8,60 23,71 58,70 65,65 80,73 104,76 141,70 161,60 145,47 130,41 122,27 109,21 106,9 99,14 92,23 78,8 68,24 57,25 47,12 35,31 27,41 14,45 17,39 11,43 4,43 2,37',
  '-9,50 -7,58 -3,59 2,51',
  '-24,64 -20,67 -13,65 -17,63',
  '-85,23 -78,22 -75,20 -81,21',
].map((text) => text.split(' ').map((pair) => pair.split(',').map(Number) as [number, number]))
const rad = Math.PI / 180
function project(lon: number, lat: number) {
  const a = (lon + 34) * rad,
    b = lat * rad,
    c = 22 * rad
  const x = Math.cos(b) * Math.sin(a),
    y = Math.sin(b) * Math.cos(c) - Math.cos(b) * Math.cos(a) * Math.sin(c)
  return {
    x: 310 + 228 * x,
    y: 286 - 228 * y,
    z: Math.sin(b) * Math.sin(c) + Math.cos(b) * Math.cos(a) * Math.cos(c),
  }
}
function inside(x: number, y: number) {
  return land.some((poly) => {
    let hit = false
    poly.forEach(([a, b], i) => {
      const [c, d] = poly[(i + 1) % poly.length]!
      if (b > y != d > y && x < ((c - a) * (y - b)) / (d - b) + a) hit = !hit
    })
    return hit
  })
}
let dots = ''
for (let lat = -75; lat < 85; lat += 1.22) {
  for (let lon = -180; lon < 180; lon += 1.22 / Math.cos(lat * rad)) {
    const p = project(lon, lat)
    if (p.z > 0 && inside(lon, lat)) dots += 'M' + p.x.toFixed(1) + ' ' + p.y.toFixed(1) + 'h.05'
  }
}
function line(lon: number | null, lat: number | null) {
  let path = '',
    visible = false
  for (let i = -180; i <= 180; i += 2) {
    if (lat === null && Math.abs(i) > 90) continue
    const p = project(lon ?? i, lat ?? i)
    if (p.z > 0) path += (visible ? 'L' : 'M') + p.x.toFixed(1) + ' ' + p.y.toFixed(1)
    visible = p.z > 0
  }
  return path
}
const mesh =
  Array.from({ length: 24 }, (_, i) => line(i * 15 - 180, null)).join('') +
  Array.from({ length: 11 }, (_, i) => line(null, i * 15 - 75)).join('')
</script>
<template>
  <svg class="globe" viewBox="0 0 620 570" aria-hidden="true">
    <defs>
      <radialGradient id="ocean" cx="40%" cy="32%" r="68%">
        <stop stop-color="#174541" />
        <stop offset=".8" stop-color="#0b2326" />
        <stop offset="1" stop-color="#0a171c" />
      </radialGradient>
      <linearGradient id="light" x2=".75" y2="1">
        <stop stop-color="#a5ffda" />
        <stop offset=".58" stop-color="#43b89f" />
        <stop offset="1" stop-color="#175353" />
      </linearGradient>
      <radialGradient id="pulse">
        <stop stop-color="#ffb05b" stop-opacity=".7" />
        <stop offset="1" stop-color="#ff8f56" stop-opacity="0" />
      </radialGradient>
    </defs>
    <g fill="none" stroke="#85eac6">
      <circle cx="310" cy="286" r="258" stroke-opacity=".16" stroke-dasharray="1 6" />
      <circle cx="310" cy="286" r="244" stroke-opacity=".13" />
      <circle cx="310" cy="286" r="228" fill="url(#ocean)" stroke="url(#light)" />
      <path :d="mesh" opacity=".13" stroke-width=".75" />
      <path :d="dots" stroke="url(#light)" stroke-linecap="round" stroke-width="2.7" />
      <ellipse cx="310" cy="286" rx="304" ry="104" transform="rotate(-26 310 286)" stroke-opacity=".37" />
      <path
        d="M185 196 Q323 -11 434 210 M185 196 Q329 125 474 322 M185 196 Q270 201 263 420"
        stroke-width="1.45"
        stroke="#99fadd"
      />
      <path
        class="signal"
        d="M185 196 Q323 -11 434 210 M185 196 Q329 125 474 322 M185 196 Q270 201 263 420"
        stroke-dasharray="5 150"
        stroke-width="3"
        stroke="#fff"
      />
      <circle cx="185" cy="196" r="65" stroke="none" fill="url(#pulse)" />
      <circle cx="185" cy="196" r="27" stroke="#ffb471" class="beacon" />
      <circle cx="185" cy="196" r="13" stroke="#ffbc85" />
      <circle cx="185" cy="196" r="6" fill="#ffd1a6" stroke="none" />
      <g
        v-for="([x, y], i) in [
          [434, 210],
          [474, 322],
          [263, 420],
        ]"
        :key="i"
      >
        <circle :cx="x" :cy="y" r="11" stroke-opacity=".7" />
        <circle :cx="x" :cy="y" r="4.5" fill="#aeffdf" />
      </g>
      <path d="M185 196 L136 138H37" stroke="#ffbd89" />
    </g>
    <text x="38" y="126" font-size="15" fill="#ffbf93" font-family="monospace">CPI / {{ stamp }}</text>
    <text x="394" y="518" font-size="12" letter-spacing="2" fill="#8fbaae" font-family="monospace">
      SIGNAL · 01
    </text>
  </svg>
</template>

<style scoped>
.signal {
  animation: flow 5s linear infinite;
}
.beacon {
  animation: ping 2.4s ease-out infinite;
  transform-origin: 185px 196px;
}
@keyframes flow {
  to {
    stroke-dashoffset: -310;
  }
}
@keyframes ping {
  0% {
    transform: scale(0.55);
  }
  80%,
  100% {
    transform: scale(1.6);
    opacity: 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .signal,
  .beacon {
    animation: none;
  }
}
</style>

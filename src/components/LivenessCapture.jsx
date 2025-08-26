import React, { useEffect, useMemo, useRef, useState } from 'react'
import * as tf from '@tensorflow/tfjs'
import '@tensorflow/tfjs-backend-webgl'
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection'
import '@mediapipe/face_mesh'

// Steps (randomised each run)
const STEPS = ['left', 'right', 'smile', 'blink']

export const LIVENESS_ACTIONS = {
  blink: {
    en: "Please blink your eyes naturally 3 times (one after another)",
    bn: "অনুগ্রহ করে স্বাভাবিকভাবে ৩ বার চোখের পলক দিন (একের পর এক)",
  },
  smile: {
    en: "Please smile naturally and hold for 1 second",
    bn: "অনুগ্রহ করে স্বাভাবিকভাবে হাসুন এবং ১ সেকেন্ড ধরে রাখুন",
  },
  left: {
    en: "Please turn your face CLEARLY to the left and hold for 2 seconds",
    bn: "অনুগ্রহ করে আপনার মুখ স্পষ্টভাবে বামে ঘুরান এবং ২ সেকেন্ড ধরে রাখুন",
  },
  right: {
    en: "Please turn your face CLEARLY to the right and hold for 2 seconds",
    bn: "অনুগ্রহ করে আপনার মুখ স্পষ্টভাবে ডানে ঘুরান এবং ২ সেকেন্ড ধরে রাখুন",
  },
}

// Coaching hints
const HINTS = {
  left: {
    center: { en: "You’re too centered/right — turn LEFT and keep still.", bn: "আপনি মাঝখানে/ডানে আছেন — বামে ঘুরিয়ে স্থির রাখুন।" },
    roll:   { en: "Keep your head level (don’t tilt).",                   bn: "মাথা সোজা রাখুন (টিল্ট করবেন না)।" },
  },
  right: {
    center: { en: "You’re too centered/left — turn RIGHT and keep still.", bn: "আপনি মাঝখানে/বামে আছেন — ডানে ঘুরিয়ে স্থির রাখুন।" },
    roll:   { en: "Keep your head level (don’t tilt).",                    bn: "মাথা সোজা রাখুন (টিল্ট করবেন না)।" },
  },
  smile: {
    weak:  { en: "Smile bigger — lift mouth corners or show a little teeth.", bn: "আর একটু হাসুন — ঠোঁটের কোণা তুলুন বা সামান্য দাঁত দেখান।" },
    relax: { en: "Relax, then smile naturally.",                              bn: "মুখ আরাম করুন, তারপর স্বাভাবিকভাবে হাসুন।" },
  },
  blink: {
    close: { en: "Close your eyes fully, then open — repeat.", bn: "চোখ সম্পূর্ণ বন্ধ করুন, তারপর খুলুন — বারবার করুন।" },
    open:  { en: "Open eyes fully between blinks.",            bn: "প্রতি ব্লিঙ্কের মাঝে চোখ পুরো খুলুন।" },
  },
}

// --- Landmark helpers
const EYE_L = { p1: 33, p2: 160, p3: 158, p4: 133, p5: 153, p6: 144 }
const EYE_R = { p1: 362, p2: 385, p3: 387, p4: 263, p5: 373, p6: 380 }
const IRIS_L = [468,469,470,471]
const IRIS_R = [473,474,475,476]
const MOUTH  = { left: 61, right: 291, top: 13, bottom: 14, upper: 0, lower: 17 }
const EARS   = { left: 234, right: 454 }
const NOSE_TIP = 1
const CHIN   = 152
const FOREHEAD = 10

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y)
const ear = (kp, s) => { const p = s; const A = dist(kp[p.p2], kp[p.p6]); const B = dist(kp[p.p3], kp[p.p5]); const C = dist(kp[p.p1], kp[p.p4]); return (A + B) / (2 * C) }
const mar = (kp) => dist(kp[MOUTH.top], kp[MOUTH.bottom]) / dist(kp[MOUTH.left], kp[MOUTH.right])
const mouthWidth = (kp) => dist(kp[MOUTH.left], kp[MOUTH.right])
const faceWidth  = (kp) => dist(kp[EARS.left], kp[EARS.right])
const rollDegrees = (kp) => { const L = kp[EYE_L.p1], R = kp[EYE_R.p4]; return Math.atan2(R.y - L.y, R.x - L.x) * 180 / Math.PI }
const yawScore = (kp) => { const nose = kp[NOSE_TIP]; const dl = dist(nose, kp[EARS.left]); const dr = dist(nose, kp[EARS.right]); return (dl - dr) / faceWidth(kp) }
const clamp = (v, a, b) => Math.min(b, Math.max(a, v))

// smoothers
const useEMA = (initial = 0, alpha = 0.12) => { const ref = React.useRef(initial); return v => (ref.current = ref.current + alpha * (v - ref.current)) }

// --- Speech helpers (with cancel)
const synth = typeof window !== 'undefined' ? window.speechSynthesis : null
const cancelSpeech = () => { try { synth && synth.cancel() } catch {} }
function speak(text, lang) {
  try {
    if (!synth) return
    cancelSpeech()
    const u = new SpeechSynthesisUtterance(text)
    const pick = () => {
      const voices = synth.getVoices()
      const v = voices.find(v => v.lang?.toLowerCase().startsWith(lang)) ||
                voices.find(v => v.lang?.toLowerCase().includes(lang.split('-')[0]))
      if (v) u.voice = v
      u.lang = v?.lang || (lang === 'bn-BD' ? 'bn-BD' : 'en-US')
      synth.speak(u)
    }
    if (synth.getVoices().length === 0) { synth.onvoiceschanged = () => pick(); setTimeout(pick, 150) } else { pick() }
  } catch {}
}
function speakBilingual({ bn, en }, mode) {
  if (mode === 'bn') speak(bn, 'bn-BD')
  else if (mode === 'en') speak(en, 'en-US')
  else { speak(bn, 'bn-BD'); setTimeout(() => speak(en, 'en-US'), 500) }
}
function stopAllSpeech() { cancelSpeech() }

// Shuffle helper
function shuffle(a) { const x = [...a]; for (let i = x.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [x[i], x[j]] = [x[j], x[i]] } return x }

// ==== Small ring buffer + stats ====
function makeRing(cap = 180) {
  const a = new Array(cap).fill(0); let i = 0, n = 0
  return {
    push(v) { a[i] = v; i = (i + 1) % cap; n = Math.min(n + 1, cap) },
    values() { return n < cap ? a.slice(0, n) : a.slice(i).concat(a.slice(0, i)) },
    length() { return n },
    last() { return n ? a[(i - 1 + cap) % cap] : 0 },
    clear() { i = 0; n = 0; a.fill(0) }
  }
}
const mean = (arr) => (arr.length ? arr.reduce((s, v) => s + v, 0) / arr.length : 0)
const variance = (arr) => { if (!arr.length) return 0; const m = mean(arr); return arr.reduce((s, v) => s + (v - m) * (v - m), 0) / arr.length }
const stddev = (arr) => Math.sqrt(variance(arr))

// ==== Tiny-image helpers ====
function laplacianVarROI(imgData, W, H, x0, y0, w, h) {
  const x1 = Math.max(1, Math.min(W - 2, Math.floor(x0))), y1 = Math.max(1, Math.min(H - 2, Math.floor(y0)))
  const x2 = Math.max(x1 + 1, Math.min(W - 2, Math.floor(x0 + w))), y2 = Math.max(y1 + 1, Math.min(H - 2, Math.floor(y0 + h)))
  const vals = []
  for (let y = y1; y < y2; y++) {
    for (let x = x1; x < x2; x++) {
      const idx = (y * W + x) * 4
      const g   = (imgData[idx] * 0.299 + imgData[idx + 1] * 0.587 + imgData[idx + 2] * 0.114)
      const idxL = (y * W + (x - 1)) * 4
      const idxR = (y * W + (x + 1)) * 4
      const idxU = ((y - 1) * W + x) * 4
      const idxD = ((y + 1) * W + x) * 4
      const gL = (imgData[idxL] * 0.299 + imgData[idxL + 1] * 0.587 + imgData[idxL + 2] * 0.114)
      const gR = (imgData[idxR] * 0.299 + imgData[idxR + 1] * 0.587 + imgData[idxR + 2] * 0.114)
      const gU = (imgData[idxU] * 0.299 + imgData[idxU + 1] * 0.587 + imgData[idxU + 2] * 0.114)
      const gD = (imgData[idxD] * 0.299 + imgData[idxD + 1] * 0.587 + imgData[idxD + 2] * 0.114)
      const L = (4 * g - gL - gR - gU - gD)
      vals.push(L)
    }
  }
  return variance(vals)
}

// ==== Similarity transform (for stabilization) ====
function fitSimilarity(from, to){
  const n = from.length
  let fx=0, fy=0, tx=0, ty=0
  for (let i=0;i<n;i++){ fx+=from[i].x; fy+=from[i].y; tx+=to[i].x; ty+=to[i].y }
  fx/=n; fy/=n; tx/=n; ty/=n
  let sxx=0, syx=0, den=0
  for (let i=0;i<n;i++){
    const x=from[i].x-fx, y=from[i].y-fy
    const X=to[i].x-tx,   Y=to[i].y-ty
    sxx += X*x + Y*y
    syx += X*y - Y*x
    den += x*x + y*y
  }
  const scale = den ? Math.sqrt(sxx*sxx + syx*syx)/den : 1
  const cos = den ? sxx/(scale*den) : 1
  const sin = den ? syx/(scale*den) : 0
  return { a: scale*cos, b: scale*sin, tx, ty, fx, fy }
}
function applySim(T, p){
  const x = p.x - T.fx, y = p.y - T.fy
  return { x: T.a*x - T.b*y + T.tx, y: T.b*x + T.a*y + T.ty }
}

// ==== PAD (3D-ish) ==== (tightened thresholds)
function makePad() {
  const noseZBuf = makeRing(120)
  const state = { lastOkAt: 0, components: { zSpread: 0, noseDepth: 0, motion: 0, texture: 0 }, overall: 0, reasons: [] }
  const TH = { Z_SPREAD_MIN: 0.0036, NOSE_DEPTH_MIN: 0.0095, MOTION_STD_MIN: 0.00085, TEXTURE_MIN: 8, TEXTURE_MAX: 800 }

  function reset() {
    noseZBuf.clear()
    state.lastOkAt = 0
    state.components = { zSpread: 0, noseDepth: 0, motion: 0, texture: 0 }
    state.overall = 0
    state.reasons = []
  }

  function score(kp, faceBox, tinyData, tW, tH, now) {
    const nose = kp[NOSE_TIP], lc = kp[EARS.left], rc = kp[EARS.right], chin = kp[CHIN], fh = kp[FOREHEAD]
    const cheeksZ = (kp[234].z + kp[454].z) / 2
    const pointsZ = [nose.z, lc.z, rc.z, chin.z, fh.z]
    const zSpread = stddev(pointsZ)
    const noseDepth = Math.max(0, (cheeksZ - nose.z))

    noseZBuf.push(nose.z)
    const motionStd = stddev(noseZBuf.values())

    const sx = (faceBox.x / (faceBox.canvasW || 1)) * tW
    const sy = (faceBox.y / (faceBox.canvasH || 1)) * tH
    const sw = (faceBox.w / (faceBox.canvasW || 1)) * tW
    const sh = (faceBox.h / (faceBox.canvasH || 1)) * tH
    const texVar = laplacianVarROI(tinyData, tW, tH, sx, sy, sw, sh)

    const sZ = clamp((zSpread - TH.Z_SPREAD_MIN) / (0.012 - TH.Z_SPREAD_MIN), 0, 1)
    const sDepth = clamp((noseDepth - TH.NOSE_DEPTH_MIN) / (0.024 - TH.NOSE_DEPTH_MIN), 0, 1)
    const sMotion = clamp((motionStd - TH.MOTION_STD_MIN) / (0.0035 - TH.MOTION_STD_MIN), 0, 1)
    const sTexLow = clamp((texVar - TH.TEXTURE_MIN) / (60 - TH.TEXTURE_MIN), 0, 1)
    const sTexHiPenalty = texVar > TH.TEXTURE_MAX ? clamp(1 - (texVar - TH.TEXTURE_MAX) / 150, 0, 1) : 1
    const sTex = clamp(sTexLow * sTexHiPenalty, 0, 1)

    const overall = clamp(0.36 * sDepth + 0.36 * sZ + 0.18 * sMotion + 0.10 * sTex, 0, 1)

    const reasons = []
    if (sDepth < 0.5) reasons.push('Weak nose depth')
    if (sZ    < 0.5) reasons.push('Flat/low curvature')
    if (sMotion < 0.5) reasons.push('Too static (no micro-motion)')
    if (sTex  < 0.4) reasons.push('Texture like print/screen')

    state.components = { zSpread, noseDepth, motion: motionStd, texture: texVar }
    state.overall = overall
    state.reasons = reasons
    if (overall > 0.70) state.lastOkAt = now
    return state
  }
  return { score, reset, state }
}

// ==== Mouth-occlusion helpers (robust to beard/headset)
function rgb2ycrcb(r,g,b){
  const y  =  0.299*r + 0.587*g + 0.114*b
  const cb = 128 - 0.168736*r - 0.331264*g + 0.5*b
  const cr = 128 + 0.5*r - 0.418688*g - 0.081312*b
  return { y, cr, cb }
}
function mouthBoxToTiny(kp, faceBox, tW, tH) {
  const ids = [61, 291, 13, 14, 78, 308]
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity
  ids.forEach(i => { const p = kp[i]; minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y) })
  const w = (maxX - minX), h = (maxY - minY)
  const cx = minX - w*0.25, cy = minY - h*0.25, cw = w*1.5, ch = h*1.5

  const sx = (cx / (faceBox.canvasW||1)) * tW
  const sy = (cy / (faceBox.canvasH||1)) * tH
  const sw = (cw / (faceBox.canvasW||1)) * tW
  const sh = (ch / (faceBox.canvasH||1)) * tH
  return { sx: Math.max(0, sx), sy: Math.max(0, sy), sw: sw, sh: sh }
}
function mouthROIStats(imgData, W, H, x0, y0, w, h){
  const x1 = Math.max(1, Math.min(W - 2, Math.floor(x0)))
  const y1 = Math.max(1, Math.min(H - 2, Math.floor(y0)))
  const x2 = Math.max(x1 + 1, Math.min(W - 2, Math.floor(x0 + w)))
  const y2 = Math.max(y1 + 1, Math.min(H - 2, Math.floor(y0 + h)))
  let skin = 0, total = 0
  let crVals = []
  for (let y = y1; y < y2; y++) {
    for (let x = x1; x < x2; x++) {
      const i = (y*W + x)*4
      const r = imgData[i], g = imgData[i+1], b = imgData[i+2]
      const {cr, cb} = rgb2ycrcb(r,g,b)
      if (cb>=77 && cb<=140 && cr>=130 && cr<=195) skin++
      crVals.push(cr)
      total++
    }
  }
  const edges = laplacianVarROI(imgData, W, H, x1, y1, (x2-x1), (y2-y1))
  const crVar = variance(crVals)
  return { skinRatio: total ? skin/total : 0, edges, crVar }
}
function makeMouthOccDetector() {
  const buf = makeRing(40) // ~0.6s
  let on = false
  function update(stats, bright){
    const LOW = bright < 0.28
    const skinLow = stats.skinRatio < (LOW ? 0.20 : 0.24)
    const edgesHigh = stats.edges > (LOW ? 190 : 160)
    const crVarLow = stats.crVar < (LOW ? 35 : 45)
    const noiseBurst = stats.edges > 450 && stats.crVar < 8
    const occludedRaw = !noiseBurst && ( (edgesHigh && crVarLow) || (skinLow && crVarLow) )
    buf.push(occludedRaw ? 1 : 0)
    const m = mean(buf.values())
    if (!on && m > 0.62) on = true
    else if (on && m < 0.38) on = false
    return { on, mean: m }
  }
  function reset(){ buf.clear(); on = false }
  return { update, reset }
}

// ===== Screen replay detectors =====
function similarityResidual(P, Q) {
  const n = P.length
  let cx=0, cy=0, Cx=0, Cy=0
  for (let i=0;i<n;i++){ cx+=P[i][0]; cy+=P[i][1]; Cx+=Q[i][0]; Cy+=Q[i][1] }
  cx/=n; cy/=n; Cx/=n; Cy/=n
  let sxx=0, syx=0, denom=0
  for (let i=0;i<n;i++){
    const x=P[i][0]-cx, y=P[i][1]-cy
    const X=Q[i][0]-Cx, Y=Q[i][1]-Cy
    sxx += X*x + Y*y
    syx += X*y - Y*x
    denom += x*x + y*y
  }
  const scale = Math.sqrt(sxx*sxx + syx*syx) / (denom || 1)
  const cos = denom ? sxx/(scale*denom) : 1
  const sin = denom ? syx/(scale*denom) : 0
  let rms = 0
  for (let i=0;i<n;i++){
    const x=P[i][0]-cx, y=P[i][1]-cy
    const Xhat = scale*(cos*x - sin*y) + Cx
    const Yhat = scale*(sin*x + cos*y) + Cy
    const dx = Q[i][0]-Xhat, dy = Q[i][1]-Yhat
    rms += dx*dx + dy*dy
  }
  return Math.sqrt(rms/n)
}
function makePlanarityChecker(){
  const ids = [33,133,362,263,61,291,1,13,14,10,152]
  let prev = null
  const ring = makeRing(60) // ~2s
  function update(kp, faceBox, tW, tH){
    const pts = ids.map(i => {
      const p = kp[i]
      return [ (p.x/(faceBox.canvasW||1))*tW, (p.y/(faceBox.canvasH||1))*tH ]
    })
    let planarNow = 0, resid = 9e9
    if (prev && prev.length===pts.length){
      let disp = 0
      for (let i=0;i<pts.length;i++){
        const dx = pts[i][0]-prev[i][0], dy = pts[i][1]-prev[i][1]
        disp += Math.hypot(dx,dy)
      }
      const avgDisp = disp / pts.length
      resid = similarityResidual(prev, pts)
      const ENOUGH_MOTION = avgDisp > 0.55
      planarNow = (ENOUGH_MOTION && resid < 0.65) ? 1 : 0
    }
    ring.push(planarNow); prev = pts
    return { score: mean(ring.values()), resid }
  }
  function reset(){ ring.clear(); prev = null }
  return { update, reset }
}
function makeFlickerDetector(){
  const vals = makeRing(120) // ~4s
  function update(tinyData, W, H, roi){
    const x1 = Math.max(1, Math.min(W-2, Math.floor(roi.x)))
    const y1 = Math.max(1, Math.min(H-2, Math.floor(roi.y)))
    const x2 = Math.max(x1+1, Math.min(W-2, Math.floor(roi.x + roi.w)))
    const y2 = Math.max(y1+1, Math.min(H-2, Math.floor(roi.y + roi.h)))
    let sum=0, n=0
    for (let y=y1;y<y2;y++){
      for (let x=x1;x<x2;x++){
        const i=(y*W+x)*4
        sum += (tinyData[i]+tinyData[i+1]+tinyData[i+2])/(3*255)
        n++
      }
    }
    const m = n ? sum/n : 0
    vals.push(m)
    const a = vals.values(); const N = a.length
    if (N < 40) return { parity:0, score:0 }
    const mu = mean(a)
    let num=0, den1=0, den2=0
    for (let i=0;i<N;i++){
      const s = (i%2===0) ? 1 : -1
      const x = a[i]-mu
      num += s*x; den1 += s*s; den2 += x*x
    }
    const r = den2 ? (num / Math.sqrt(den1*den2)) : 0
    return { parity: r, score: Math.abs(r) }
  }
  function reset(){ vals.clear() }
  return { update, reset }
}
function bezelScore(tinyData, W, H, faceTiny){
  const xL = Math.max(1, Math.floor(faceTiny.x - faceTiny.w*0.35))
  const xR = Math.min(W-2, Math.floor(faceTiny.x + faceTiny.w*1.35))
  const y1 = Math.max(1, Math.floor(faceTiny.y - faceTiny.h*0.2))
  const y2 = Math.min(H-2, Math.floor(faceTiny.y + faceTiny.h*1.2))
  const run = (x) => {
    let s=0
    for (let y=y1;y<y2;y++){
      const i=(y*W+x)*4, il=(y*W+(x-1))*4
      const gx = Math.abs((tinyData[i]-tinyData[il]) + (tinyData[i+1]-tinyData[il+1]) + (tinyData[i+2]-tinyData[il+2]))/3
      s += gx
    }
    return s/ (y2-y1)
  }
  const sL = run(xL), sR = run(xR)
  const sIn = run(Math.floor(faceTiny.x+faceTiny.w*0.5))
  const score = Math.max(0, ((sL+sR)/2 - sIn) / 30)
  return Math.min(score, 1.2)
}

// ===== Freeze detector =====
function makeFreezeDetector(){
  const dx = makeRing(75) // ~1.2s @ 60fps (tune if low-FPS cams)
  let prev = null
  function update(kp){
    if(!prev){ prev = kp.map(p=>({x:p.x,y:p.y})); return {frozen:false, score:0}; }
    let s=0
    for(let i=0;i<kp.length;i++){
      const d = Math.hypot(kp[i].x-prev[i].x, kp[i].y-prev[i].y)
      s += d
    }
    s /= kp.length
    dx.push(s)
    prev = kp.map(p=>({x:p.x,y:p.y}))
    const m = mean(dx.values())
    const frozen = m < 0.015
    return { frozen, score: m }
  }
  function reset(){ dx.clear(); prev=null }
  return { update, reset }
}

// === Randomization helpers ===
const randInt = (a,b)=>Math.floor(Math.random()*(b-a+1))+a;
const randJitter = (base, jitter)=> base + (Math.random()*2-1)*jitter;

export default function LivenessCapture({
  onComplete,
  postUrl = '',
  captureDelayMs = 2300,
  serverProvidedNonce = null // optional server nonce to echo back
}) {
  const videoRef = useRef(null), overlayRef = useRef(null), tinyRef = useRef(null)
  const [ready, setReady] = useState(false), [detector, setDetector] = useState(null)

  // UI state
  const [facesCount, setFacesCount] = useState(0)
  const [stepList, setStepList] = useState(() => shuffle(STEPS))
  const [idx, setIdx] = useState(0)
  const [status, setStatus] = useState('Init camera…')
  const [voiceOn, setVoiceOn] = useState(true)
  const [langMode, setLangMode] = useState('both')
  const [showOverlay, setShowOverlay] = useState(true)
  const [passportBase64, setPassportBase64] = useState(null)
  const [finalizing, setFinalizing] = useState(false)

  // warnings / hints
  const [hint, setHint] = useState(null)
  const lastHintAt = useRef(0)
  const HINT_TTS_COOLDOWN = 1800

  // demo
  const [demoPlaying, setDemoPlaying] = useState(false)
  const [demoStepIdx, setDemoStepIdx] = useState(-1)
  const demoTimerRef = useRef(null)

  // metrics / baseline
  const [metrics, setMetrics] = useState({ earL: 0, earR: 0, mar: 0, yaw: 0, roll: 0, bright: 0 })
  const base = useRef({
    earOpen: 0.28, marNeutral: 0.25, mouthWidth: 60, faceWidth: 180,
    cornerLy: 0, cornerRy: 0, bright: 0.5,
    anchors: { eyeL: {x:0,y:0}, eyeR: {x:0,y:0}, nose: {x:0,y:0} }
  })
  const emaBright = useEMA(0.5, 0.2)

  // capture & gates
  const captureTimerRef = useRef(null)
  const captureStartRef = useRef(0)

  const T = useMemo(() => ({
    EAR_BLINK_DROP: 0.22,
    EAR_OPEN_MIN: 0.19,
    SMILE_MAR_DELTA: 0.006, SMILE_MAR_MINABS: 0.055,
    SMILE_WIDTH_INC: 0.012, SMILE_CORNER_LIFT: 0.010,
    YAW_LEFT: -0.08, YAW_RIGHT: 0.08,
    ROLL_NEUTRAL_DEG: 10, BRIGHT_MIN: 0.18,
  }), [])

  // Random per-run challenge
  const blinkRequiredRef = useRef(randInt(2,4))
  const HOLD_SMILE_MS_BASE = 1000
  const HOLD_YAW_MS_BASE   = 2000
  const HOLD_JITTER_MS     = 400
  const HOLD_SMILE_MS = useRef(randJitter(HOLD_SMILE_MS_BASE, HOLD_JITTER_MS))
  const HOLD_YAW_MS   = useRef(randJitter(HOLD_YAW_MS_BASE,   HOLD_JITTER_MS))

  const CALIBRATION_MS = 900

  // PAD
  const pad = useRef(makePad())
  const [padState, setPadState] = useState({ overall: 0, components: { zSpread: 0, noseDepth: 0, motion: 0, texture: 0 }, reasons: [], lastOkAt: 0 })
  const PAD_HOLD_OK_MS = 1000

  // Mouth-occlusion detector
  const mouthOcc = useRef(makeMouthOccDetector())
  const [maskDebug, setMaskDebug] = useState({ skin: 0, edges: 0, crVar: 0, mean: 0, on: false })

  // Screen replay detectors
  const planarRef  = useRef(makePlanarityChecker())
  const flickerRef = useRef(makeFlickerDetector())
  const [screenDebug, setScreenDebug] = useState({ planar: 0, resid: 0, flicker: 0, bezel: 0 })

  // Freeze detector
  const freezeRef = useRef(makeFreezeDetector())

  const debugOnRef = useRef(false)

  // Speak primary step wording on change (stop previous)
  useEffect(() => {
    const key = stepList[idx]
    if (!key || !voiceOn || finalizing) return
    stopAllSpeech()
    speakBilingual(LIVENESS_ACTIONS[key], langMode)
    return () => stopAllSpeech()
  }, [idx, stepList, voiceOn, langMode, finalizing])

  // Camera + model
  useEffect(() => {
    let stream, cancelled = false
    ;(async () => {
      try {
        await tf.setBackend('webgl'); await tf.ready()
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
        if (cancelled) return
        const v = videoRef.current; v.srcObject = stream; await v.play()
        const det = await faceLandmarksDetection.createDetector(faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh, {
          runtime: 'mediapipe', refineLandmarks: true, maxFaces: 1,
          solutionPath: 'https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh'
        })
        setDetector(det); setReady(true); setStatus('Calibrating… keep still')
      } catch (e) { console.error(e); setStatus('Camera/Model error') }
    })()
    return () => { cancelled = true; stopAllSpeech(); if (stream) stream.getTracks().forEach(t => t.stop()) }
  }, [])
  useEffect(() => () => { if (captureTimerRef.current) clearTimeout(captureTimerRef.current); if (demoTimerRef.current) clearInterval(demoTimerRef.current); stopAllSpeech() }, [])

  function startDemo() {
    if (demoPlaying) return
    setDemoPlaying(true); setDemoStepIdx(0)
    let i = 0
    demoTimerRef.current = setInterval(() => {
      if (i >= stepList.length) {
        clearInterval(demoTimerRef.current); demoTimerRef.current = null
        setDemoPlaying(false); setDemoStepIdx(-1)
        return
      }
      const key = stepList[i]
      if (!finalizing) speakBilingual(LIVENESS_ACTIONS[key], langMode)
      setDemoStepIdx(i)
      i++
    }, 2200)
  }

  // Main loop
  useEffect(() => {
    if (!ready || !detector) return
    let raf
    const v = videoRef.current, canvas = overlayRef.current, ctx = canvas.getContext('2d'), tiny = tinyRef.current, tctx = tiny.getContext('2d')
    let holdMs = 0, calibMs = 0
    let blinkCount = 0

    // Blink hysteresis state
    let blinkState = 'open'
    let lastClosedAt = 0, lastOpenedAt = performance.now()

    let hadFace = false

    const loop = async () => {
      raf = requestAnimationFrame(loop)
      if (v.readyState < 2) return
      const w = canvas.width = v.videoWidth, h = canvas.height = v.videoHeight
      ctx.save(); ctx.scale(-1, 1); ctx.translate(-w, 0); ctx.clearRect(0, 0, w, h)

      // brightness (tiny)
      tctx.drawImage(v, 0, 0, tiny.width, tiny.height)
      const tinyImage = tctx.getImageData(0, 0, tiny.width, tiny.height)
      let sum = 0; for (let i = 0; i < tinyImage.data.length; i += 4) { sum += (tinyImage.data[i] + tinyImage.data[i + 1] + tinyImage.data[i + 2]) / (3 * 255) }
      const bright = emaBright(sum / (tinyImage.data.length / 4))

      // estimate
      let faces = []
      try { faces = await detector.estimateFaces(v, { flipHorizontal: true }) } catch {}
      setFacesCount(faces.length)

      if (!faces.length) {
        if (hadFace) { pad.current.reset(); mouthOcc.current.reset(); planarRef.current.reset(); flickerRef.current.reset(); freezeRef.current.reset() }
        hadFace = false
        setStatus('No face detected — center your face & move closer')
        drawOverlay(ctx, w, h)
        ctx.restore()
        return
      } else if (!hadFace) {
        pad.current.reset(); mouthOcc.current.reset(); planarRef.current.reset(); flickerRef.current.reset(); freezeRef.current.reset()
        hadFace = true
      }

      const kp = faces[0].keypoints
      const xs = kp.map(p => p.x), ys = kp.map(p => p.y)
      const faceBox = { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys), canvasW: w, canvasH: h }

      const earL = ear(kp, EYE_L), earR = ear(kp, EYE_R)
      const mouthAR = mar(kp), mWidth = mouthWidth(kp)
      const yaw = yawScore(kp), roll = rollDegrees(kp)
      const avgEAR = (earL + earR) / 2

      setMetrics({ earL, earR, mar: mouthAR, yaw, roll, bright })

      // calibration
      if (calibMs < CALIBRATION_MS) {
        calibMs += 16
        base.current.earOpen = 0.9 * base.current.earOpen + 0.1 * avgEAR
        base.current.marNeutral = 0.9 * base.current.marNeutral + 0.1 * mouthAR
        base.current.mouthWidth = 0.9 * base.current.mouthWidth + 0.1 * mWidth
        base.current.faceWidth = 0.9 * base.current.faceWidth + 0.1 * faceWidth(kp)
        base.current.cornerLy = 0.9 * base.current.cornerLy + 0.1 * kp[61].y
        base.current.cornerRy = 0.9 * base.current.cornerRy + 0.1 * kp[291].y
        base.current.bright = 0.9 * base.current.bright + 0.1 * bright
        base.current.anchors = { eyeL: {x: kp[33].x, y: kp[33].y}, eyeR: {x: kp[263].x, y: kp[263].y}, nose: {x: kp[1].x, y: kp[1].y} }
        setStatus('Calibrating… keep still')
        drawOverlay(ctx, w, h)
        ctx.restore(); return
      }

      if (bright < T.BRIGHT_MIN) {
        setStatus('Too dark — add light or move closer')
        drawOverlay(ctx, w, h)
        ctx.restore(); return
      }

      // Build stabilization transform from current anchors → baseline anchors
      const Tsim = fitSimilarity(
        [ {x:kp[33].x,y:kp[33].y}, {x:kp[263].x,y:kp[263].y}, {x:kp[1].x,y:kp[1].y} ],
        [ base.current.anchors.eyeL, base.current.anchors.eyeR, base.current.anchors.nose ]
      )

      // Compute aligned (stabilized) landmarks
      const aEye = {
        L: { top: applySim(Tsim, {x: kp[160].x, y: kp[160].y}), bot: applySim(Tsim, {x: kp[144].x, y: kp[144].y}), l: applySim(Tsim, {x: kp[33].x, y: kp[33].y}), r: applySim(Tsim, {x: kp[133].x, y: kp[133].y}) },
        R: { top: applySim(Tsim, {x: kp[385].x, y: kp[385].y}), bot: applySim(Tsim, {x: kp[380].x, y: kp[380].y}), l: applySim(Tsim, {x: kp[362].x, y: kp[362].y}), r: applySim(Tsim, {x: kp[263].x, y: kp[263].y}) },
      }
      const aMouth = {
        L: applySim(Tsim, {x: kp[61].x, y: kp[61].y}),
        R: applySim(Tsim, {x: kp[291].x, y: kp[291].y}),
        T: applySim(Tsim, {x: kp[13].x, y: kp[13].y}),
        B: applySim(Tsim, {x: kp[14].x, y: kp[14].y})
      }
      const earAligned = () => {
        const d1 = Math.hypot(aEye.L.top.x - aEye.L.bot.x, aEye.L.top.y - aEye.L.bot.y)
        const d2 = Math.hypot(aEye.R.top.x - aEye.R.bot.x, aEye.R.top.y - aEye.R.bot.y)
        const w1 = Math.hypot(aEye.L.l.x - aEye.L.r.x, aEye.L.l.y - aEye.L.r.y)
        const w2 = Math.hypot(aEye.R.l.x - aEye.R.r.x, aEye.R.l.y - aEye.R.r.y)
        return ((d1/w1) + (d2/w2))/2
      }
      const marAligned = () => {
        const v = Math.hypot(aMouth.T.x - aMouth.B.x, aMouth.T.y - aMouth.B.y)
        const w2 = Math.hypot(aMouth.L.x - aMouth.R.x, aMouth.L.y - aMouth.R.y)
        return v / w2
      }
      const mouthWidthAligned = () => Math.hypot(aMouth.L.x - aMouth.R.x, aMouth.L.y - aMouth.R.y)

      // PAD (3D-ish)
      const now = performance.now()
      const padRes = pad.current.score(kp, faceBox, tinyImage.data, tiny.width, tiny.height, now)
      setPadState({ overall: padRes.overall, components: padRes.components, reasons: padRes.reasons, lastOkAt: padRes.lastOkAt })
      const padGatesOk =
        (padRes.components.motion > 0.0010) &&
        (padRes.components.zSpread > 0.0050) &&
        (padRes.components.noseDepth > 0.0100)
      const padOkCore = (padRes.overall > 0.75) && padGatesOk

      // Mouth occlusion (mask/cover)
      const { sx, sy, sw, sh } = mouthBoxToTiny(kp, faceBox, tiny.width, tiny.height)
      const mStats = mouthROIStats(tinyImage.data, tiny.width, tiny.height, sx, sy, sw, sh)
      const occ = mouthOcc.current.update(mStats, bright)
      const maskOn = occ.on
      setMaskDebug({ skin: mStats.skinRatio, edges: mStats.edges, crVar: mStats.crVar, mean: occ.mean, on: maskOn })

      // Screen replay checks (majority vote; stricter)
      const plan = planarRef.current.update(kp, faceBox, tiny.width, tiny.height)
      const faceTiny = {
        x: (faceBox.x/(w||1))*tiny.width,
        y: (faceBox.y/(h||1))*tiny.height,
        w: (faceBox.w/(w||1))*tiny.width,
        h: (faceBox.h/(h||1))*tiny.height
      }
      const flick = flickerRef.current.update(tinyImage.data, tiny.width, tiny.height, faceTiny)
      const bezel = bezelScore(tinyImage.data, tiny.width, tiny.height, faceTiny)
      setScreenDebug({ planar: plan.score, resid: plan.resid, flicker: flick.score, bezel })
      const screenVotes =
        (plan.score > 0.62 ? 1 : 0) +   // was 0.78
        (flick.score > 0.28 ? 1 : 0) +  // was 0.38
        (bezel      > 0.65 ? 1 : 0)     // was 0.75
      const SCREEN_SUSPECT = (screenVotes >= 2) || (bezel > 0.90) // strong bezel alone triggers

      // Freeze detector (anti-photo / paused video)
      const freezeRes = freezeRef.current.update(kp)
      if (freezeRes.frozen) {
        setStatus('No natural micro-motion — move slightly & try again')
        drawOverlay(ctx, w, h, { pills: { padOkNow: padOkCore, maskOn, screenSuspect: SCREEN_SUSPECT } })
        ctx.restore(); return
      }

      const pills = { padOkNow: padOkCore, maskOn, screenSuspect: SCREEN_SUSPECT }
      const step = stepList[idx]

      // After last step → finalization & capture gate
      if (!step) {
        setFinalizing(true)
        stopAllSpeech()

        if (maskOn) {
          setStatus('Face covering detected — please uncover mouth for capture')
          drawOverlay(ctx, w, h, { countdown: null, pills })
          ctx.restore(); return
        }

        if (SCREEN_SUSPECT) {
          setStatus('Screen replay suspected — show your real face (no phone screen)')
          drawOverlay(ctx, w, h, { countdown: null, pills })
          ctx.restore(); return
        }

        if (captureTimerRef.current) {
          const recentOk = (now - (padRes.lastOkAt || 0)) < PAD_HOLD_OK_MS
          if (!padOkCore || !recentOk) {
            clearTimeout(captureTimerRef.current)
            captureTimerRef.current = null
            setStatus('Liveness lost — hold steady')
            drawOverlay(ctx, w, h, { countdown: null, pills })
            ctx.restore(); return
          }
        } else {
          if (!padOkCore) {
            setStatus('Anti-spoof check not passed — hold steady in good light')
            drawOverlay(ctx, w, h, { countdown: null, pills }); ctx.restore(); return
          }
          const PAD_RECENT_OK = (now - (padRes.lastOkAt || 0)) < PAD_HOLD_OK_MS
          if (!PAD_RECENT_OK) {
            setStatus('Verifying liveness…'); drawOverlay(ctx, w, h, { pills }); ctx.restore(); return
          }
          captureStartRef.current = now
          captureTimerRef.current = setTimeout(async () => {
            captureTimerRef.current = null
            await captureAndFinish(v, faceBox)
          }, captureDelayMs)
        }

        const left = captureTimerRef.current ? Math.max(0, captureDelayMs - (now - captureStartRef.current)) : captureDelayMs
        const secs = (left / 1000).toFixed(1)
        setStatus(`All steps & PAD passed — capturing in ${secs}s`)
        drawOverlay(ctx, w, h, { countdown: secs, pills })
        ctx.restore(); return
      }

      // BLOCK progression whenever PAD core or screen flags are failing
      if (!padOkCore || SCREEN_SUSPECT) {
        holdMs = 0
        setStatus(!padOkCore ? 'Hold steady — verifying liveness' : 'Screen replay suspected — remove the screen and try again')
        drawOverlay(ctx, w, h, { pills })
        ctx.restore(); return
      }

      // validate current step
      let ok = false, progress = 0, needed = 1000
      let localHint = null, isWrong = false

      // Iris parallax helper
      const eyeBoxAndIrisRatio = (kp, eye)=>{
        const e = eye==='L' ? EYE_L : EYE_R;
        const irisIds = eye==='L' ? IRIS_L : IRIS_R;
        const irisCx = irisIds.reduce((s,i)=>s+kp[i].x,0)/irisIds.length;
        const l = kp[e.p1], r = kp[e.p4];
        const eyeW = Math.hypot(l.x - r.x, l.y - r.y);
        const rel = (irisCx - Math.min(l.x, r.x)) / (eyeW || 1); // 0..1 left->right
        return clamp(rel, 0, 1);
      }

      if (step === 'left' || step === 'right') {
        needed = HOLD_YAW_MS.current
        const yawOk = (step==='left') ? (yaw < T.YAW_LEFT) : (yaw > T.YAW_RIGHT)
        const rollOk = Math.abs(roll) <= T.ROLL_NEUTRAL_DEG
        const irisL = eyeBoxAndIrisRatio(kp,'L')
        const irisR = eyeBoxAndIrisRatio(kp,'R')
        // When turning LEFT, irises bias RIGHT (toward nose). For RIGHT, bias LEFT.
        const irisTowardNose =
          (step==='left'  ? (irisL > 0.52 && irisR > 0.48)
                          : (irisL < 0.48 && irisR < 0.52))
        ok = yawOk && irisTowardNose && rollOk
        progress = clamp(Math.abs(yaw / (step==='left'?T.YAW_LEFT:T.YAW_RIGHT)), 0, 1)
        setStatus(step==='left' ? 'Turn LEFT and hold' : 'Turn RIGHT and hold')
        if (!yawOk) { localHint = step==='left' ? HINTS.left.center : HINTS.right.center; isWrong = true }
        else if (!rollOk) { localHint = step==='left' ? HINTS.left.roll : HINTS.right.roll; isWrong = true }
        else if (!irisTowardNose) { localHint = { en: 'Move your EYES with the head turn (look toward your nose).', bn: 'মুখ ঘোরানোর সাথে চোখও নড়ান (নাকের দিকে তাকান)।' }; isWrong = true }
      }

      if (step === 'smile') {
        needed = HOLD_SMILE_MS.current
        if (maskOn) {
          setStatus('Remove mask, then smile')
          localHint = { en: "Uncover your mouth and try again.", bn: "মুখটি খুলুন এবং আবার চেষ্টা করুন।" }
          isWrong = true; ok = false
        } else {
          const mWidthNow = mouthWidthAligned()
          const widthInc = (mWidthNow - base.current.mouthWidth) / (base.current.faceWidth || 1)
          const liftL = (base.current.cornerLy - aMouth.L.y) / (base.current.faceWidth || 1)
          const liftR = (base.current.cornerRy - aMouth.R.y) / (base.current.faceWidth || 1)
          const lift = (liftL + liftR) / 2
          const marNow = marAligned()
          const marGood   = (marNow > base.current.marNeutral + T.SMILE_MAR_DELTA) && (marNow > T.SMILE_MAR_MINABS)
          const widthGood = widthInc > (T.SMILE_WIDTH_INC * 1.1)
          const liftGood  = lift > (T.SMILE_CORNER_LIFT * 1.1)
          ok = (marGood && liftGood) || (widthGood && liftGood)
          progress = clamp(((widthInc / (T.SMILE_WIDTH_INC*1.1)) + (lift / (T.SMILE_CORNER_LIFT*1.1)) + ((marNow - (base.current.marNeutral + T.SMILE_MAR_DELTA)) / 0.05)) / 3, 0, 1)
          setStatus('Smile and hold')
          if (!ok) { localHint = (marNow < base.current.marNeutral + T.SMILE_MAR_DELTA) ? HINTS.smile.weak : HINTS.smile.relax; isWrong = true }
        }
      }

      if (step === 'blink') {
        const earOpenRef = base.current.earOpen || 0.28
        const EAR_OPEN_MIN = Math.max(0.20, earOpenRef * 0.90)
        const EAR_CLOSED_MAX = Math.min(0.22, Math.max(0.12, earOpenRef * 0.55))
        const BLINK_MIN_CLOSE_MS = 90
        const BLINK_MIN_OPEN_MS  = 120

        const eAligned = earAligned()
        const nowMs = performance.now()
        if (eAligned <= EAR_CLOSED_MAX) {
          if (blinkState !== 'closed') { blinkState = 'closed'; lastClosedAt = nowMs }
        } else if (eAligned >= EAR_OPEN_MIN) {
          if (blinkState === 'closed') {
            const closedFor = nowMs - lastClosedAt
            const openedFor = nowMs - lastOpenedAt
            if (closedFor >= BLINK_MIN_CLOSE_MS && openedFor >= BLINK_MIN_OPEN_MS) { blinkCount++ }
          }
          blinkState = 'open'
          lastOpenedAt = nowMs
        }

        const needN = blinkRequiredRef.current
        ok = blinkCount >= needN
        progress = Math.min(1, blinkCount / needN)
        setStatus(`Blink ${needN}x (${blinkCount}/${needN})`)

        if (eAligned > EAR_OPEN_MIN && !ok) { localHint = HINTS.blink.close; isWrong = true }
        if (eAligned < EAR_CLOSED_MAX && !ok) { localHint = HINTS.blink.open; isWrong = true }
      }

      // hold timer
      if (step !== 'blink') { if (ok) { holdMs += 16 } else { holdMs = 0 } }

      // progress ring
      const px = w - 90, py = 80
      ctx.beginPath(); ctx.strokeStyle = isWrong ? 'rgba(244,63,94,0.95)' : 'rgba(99,102,241,0.95)'; ctx.lineWidth = 8
      const angle = Math.PI * 2 * (step === 'blink' ? progress : clamp(holdMs / needed, 0, 1))
      ctx.arc(px, py, 30, -Math.PI / 2, -Math.PI / 2 + angle); ctx.stroke()

      // show/speak hint (throttled)
      if (isWrong && localHint) {
        setHint(localHint)
        const t = performance.now()
        if (voiceOn && !finalizing && t - lastHintAt.current > HINT_TTS_COOLDOWN) {
          stopAllSpeech()
          speakBilingual(localHint, langMode)
          lastHintAt.current = t
        }
      } else {
        setHint(null)
      }

      // Step complete?
      const doneNow = (step !== 'blink' && holdMs > needed) || (step === 'blink' && ok)
      if (doneNow) {
        holdMs = 0; blinkCount = 0; blinkState = 'open'
        setIdx(i => i + 1)
        stopAllSpeech()
        setStatus('Good! Next step →'); setHint(null)
      }

      drawOverlay(ctx, w, h, {
        demo: demoPlaying ? { idx: demoStepIdx, total: stepList.length, title: stepList[demoStepIdx] } : null,
        pills
      })
      ctx.restore()
    }
    tinyRef.current.width = 64; tinyRef.current.height = 36
    loop()
    return () => cancelAnimationFrame(raf)
  }, [ready, detector, idx, stepList, showOverlay, langMode, voiceOn, captureDelayMs, demoPlaying, demoStepIdx])

  // Overlay
  function drawOverlay(ctx, w, h, opts = {}) {
    const { demo = null, countdown = null, pills = {} } = opts
    const { padOkNow = false, maskOn = false, screenSuspect = false } = pills

    if (showOverlay) {
      ctx.save()
      ctx.fillStyle = 'rgba(255,255,255,0.07)'
      ctx.fillRect(0, 0, w, h)
      ctx.restore()
    }

    // Demo header
    if (demo) {
      ctx.save()
      ctx.fillStyle = 'rgba(15,23,42,0.9)'
      ctx.fillRect(w / 2 - 140, 14, 280, 36)
      ctx.fillStyle = '#fff'; ctx.font = '600 16px ui-sans-serif,system-ui'; ctx.textAlign = 'center'
      ctx.fillText(`DEMO — Step ${demo.idx + 1}/${demo.total}`, w / 2, 38)
      const p = (demo.idx + 1) / demo.total
      ctx.fillStyle = 'rgba(99,102,241,1)'
      ctx.fillRect(w / 2 - 140, 52, 280 * p, 6)
      ctx.restore()
    }

    // Pills
    ctx.save()
    ctx.setTransform(1,0,0,1,0,0)

    const padPill = padOkNow
      ? { bg: 'rgba(16,185,129,0.95)', text: '#fff', label: 'PAD: OK' }
      : { bg: 'rgba(239,68,68,0.95)', text: '#fff', label: 'PAD: fail' }

    ctx.fillStyle = padPill.bg
    ctx.fillRect(18, 18, 130, 30)
    ctx.fillStyle = padPill.text; ctx.font = '600 14px ui-sans-serif,system-ui'
    ctx.fillText(padPill.label, 26, 38)

    const maskPill = maskOn
      ? { bg: 'rgba(239,68,68,0.95)', text: '#fff', label: 'MASK: YES' }
      : { bg: 'rgba(16,185,129,0.95)', text: '#fff', label: 'MASK: NO' }
    ctx.fillStyle = maskPill.bg
    ctx.fillRect(156, 18, 130, 30)
    ctx.fillStyle = maskPill.text
    ctx.fillText(maskPill.label, 164, 38)

    const screenBad = !!screenSuspect
    ctx.fillStyle = screenBad ? 'rgba(239,68,68,0.95)' : 'rgba(16,185,129,0.95)'
    ctx.fillRect(294, 18, 150, 30)
    ctx.fillStyle = '#fff'
    ctx.font = '600 14px ui-sans-serif,system-ui'
    ctx.fillText(screenBad ? 'SCREEN? YES' : 'SCREEN: NO', 302, 38)

    ctx.restore()

    // Big hint
    if (hint) {
      const text = (langMode === 'bn') ? hint.bn : (langMode === 'en' ? hint.en : `${hint.bn}  •  ${hint.en}`)
      ctx.save()
      ctx.fillStyle = 'rgba(239, 68, 68, 0.95)'
      const padX = 16
      ctx.font = '600 16px ui-sans-serif,system-ui'
      const tw = ctx.measureText(text).width
      const x = Math.max(20, (w - tw) / 2 - padX)
      const y = h - 76
      ctx.fillRect(x, y, tw + padX * 2, 40)
      ctx.fillStyle = '#fff'
      ctx.fillText(text, x + padX, y + 26)
      ctx.restore()
    }

    // Countdown
    if (countdown) {
      ctx.save()
      ctx.fillStyle = 'rgba(0,0,0,0.35)'
      ctx.fillRect(0, 0, w, h)
      ctx.fillStyle = '#fff'
      ctx.font = '700 54px ui-sans-serif,system-ui'
      ctx.textAlign = 'center'
      ctx.fillText(`Capturing in ${countdown}s`, w / 2, h / 2)
      ctx.restore()
    }
  }

  // capture + crop
  async function captureAndFinish(videoEl, faceBox) {
    const w = videoEl.videoWidth, h = videoEl.videoHeight
    const c = document.createElement('canvas'); c.width = w; c.height = h
    const cx = c.getContext('2d'); cx.translate(w, 0); cx.scale(-1, 1); cx.drawImage(videoEl, 0, 0, w, h)
    const fullBase64 = c.toDataURL('image/png')

    const side = Math.min(w, h)
    let cx0 = 0, cy0 = 0, csize = side
    if (faceBox) {
      const size = Math.max(faceBox.w, faceBox.h) * 1.6
      const centerX = faceBox.x + faceBox.w / 2
      const centerY = faceBox.y + faceBox.h / 2 - faceBox.h * 0.15
      csize = Math.min(side, Math.max(220, size))
      cx0 = Math.max(0, Math.min(w - csize, centerX - csize / 2))
      cy0 = Math.max(0, Math.min(h - csize, centerY - csize / 2))
    }
    const passportSize = 600
    const pc = document.createElement('canvas'); pc.width = passportSize; pc.height = passportSize
    const pcx = pc.getContext('2d')
    pcx.drawImage(c, cx0, cy0, csize, csize, 0, 0, passportSize, passportSize)
    const passportBase64 = pc.toDataURL('image/png')

    setPassportBase64(passportBase64)
    const payload = {
      base64: fullBase64,
      passportBase64,
      completedSteps: stepList,
      baselines: base.current,
      metricsLast: metrics,
      runtime: 'mediapipe',
      ts: new Date().toISOString(),
      pad: padState,
      screen: screenDebug,
      challenge: { steps: stepList, nonce: serverProvidedNonce ?? null }
    }
    if (postUrl) { try { await fetch(postUrl, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image: passportBase64, meta: payload }) }) } catch {} }
    onComplete && onComplete(payload)
    setStatus('Done!')
    stopAllSpeech()
  }

  function restart() {
    if (captureTimerRef.current) { clearTimeout(captureTimerRef.current); captureTimerRef.current = null }
    setFinalizing(false)
    stopAllSpeech()
    setStepList(shuffle(STEPS)); setIdx(0); setStatus('Calibrating… keep still'); setPassportBase64(null)
    setHint(null); setDemoPlaying(false); setDemoStepIdx(-1)
    pad.current.reset()
    mouthOcc.current.reset()
    planarRef.current.reset()
    flickerRef.current.reset()
    freezeRef.current.reset()
    // re-randomize
    blinkRequiredRef.current = randInt(2,4)
    HOLD_SMILE_MS.current = randJitter(HOLD_SMILE_MS_BASE, HOLD_JITTER_MS)
    HOLD_YAW_MS.current   = randJitter(HOLD_YAW_MS_BASE,   HOLD_JITTER_MS)
  }

  const rightPanel = passportBase64 ? (
    <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
      <h3 className="font-semibold mb-2 text-gray-600">Photo preview</h3>
      <div className="flex items-center flex-col gap-4">
        <img src={passportBase64} className="w-40 h-40 rounded object-cover border border-slate-200" alt="Passport" />
        <button onClick={restart} className="inline-flex items-center px-3 py-2 rounded-xl bg-red-500 border border-red-600 hover:bg-red-600 text-white">Retake</button>
      </div>
    </div>
  ) : (
    <div className="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm space-y-3">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h3 className="font-semibold text-blue-700">Instructions</h3>
        <div className="flex items-center gap-2 w-full">
          <label className="inline-flex items-center text-sm bg-blue-500 border border-slate-200 rounded px-2 py-1 text-white">
            <input type="checkbox" checked={voiceOn} onChange={e => { setVoiceOn(e.target.checked); if (!e.target.checked) stopAllSpeech() }} className="mr-2" />
            Voice
          </label>
          <label className="inline-flex items-center text-sm bg-blue-500 border border-slate-200 rounded px-2 py-1 text-white">
            <input type="checkbox" checked={showOverlay} onChange={e => setShowOverlay(e.target.checked)} className="mr-2" />
            Demo overlay
          </label>
          <select value={langMode} onChange={e => { setLangMode(e.target.value); stopAllSpeech() }} className="bg-blue-500 border border-slate-200 rounded px-2 py-1 text-sm text-white">
            <option value="both">বাংলা + English</option>
            <option value="bn">বাংলা</option>
            <option value="en">English</option>
          </select>
          <button onClick={startDemo} className="inline-flex items-center px-3 py-1 rounded-xl bg-blue-500 border border-slate-200 hover:bg-blue-600 text-white">
            Play Demo
          </button>
          <button onClick={() => { debugOnRef.current = !debugOnRef.current }} className="ml-auto inline-flex items-center px-3 py-1 rounded-xl bg-slate-100 border border-slate-300 hover:bg-slate-50 text-slate-700">
            {debugOnRef.current ? 'Hide' : 'Show'} Debug
          </button>
        </div>
      </div>

      <ol className="space-y-2 max-h-[60vh] overflow-auto pr-1">
        {stepList.map((k, i) => {
          const active = i === idx, done = i < idx
          const demoActive = demoPlaying && i === demoStepIdx
          const t = LIVENESS_ACTIONS[k]
          return (
            <li key={i} className={
              "flex items-start gap-3 p-3 rounded-xl border transition " +
              (demoActive ? "border-indigo-400 bg-indigo-50" :
                active ? "border-indigo-300 bg-indigo-50" :
                  "border-slate-200 bg-white") +
              (done ? ' opacity-70' : '')
            }>
              <div className={"mt-0.5 w-6 h-6 rounded-full flex items-center justify-center border " + (done ? 'bg-emerald-500/90 border-emerald-400 text-white' : 'bg-white border-slate-200 text-slate-700')}>
                {done ? '✓' : i + 1}
              </div>
              <div>
                <div className="font-semibold capitalize text-black">{k}</div>
                <div className="text-xs text-slate-900">{t.bn}</div>
                <div className="text-xs text-slate-600">{t.en}</div>
              </div>
            </li>
          )
        })}
      </ol>
    </div>
  )

  return (
    <div className="w-full grid grid-cols-12 gap-6">
      {/* Camera */}
      <div className="col-span-12 lg:col-span-7 bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">
        <div className="relative aspect-video">
          <video ref={videoRef} className="absolute inset-0 w-full h-full object-cover scale-x-[-1]" playsInline muted />
          <canvas ref={overlayRef} className="absolute inset-0 w-full h-full pointer-events-none" />
          <canvas ref={tinyRef} className="hidden" />
          <div className="absolute top-0 left-0 right-0 p-3 flex items-center justify-end">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-gray-100 border text-gray-600 border-slate-200 mr-2 text-sm">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
              Camera Ready
            </div>
            <div className="flex items-center gap-2">
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-gray-100 border text-gray-600 border-slate-200 text-sm">Faces: {facesCount}</div>
              <button onClick={restart} className="inline-flex items-center px-3 py-1 rounded-full bg-gray-100 border text-gray-600 border-slate-200 text-sm hover:bg-slate-50">Restart</button>
            </div>
          </div>
          <div className="absolute bottom-0 left-0 right-0 p-4 bg-gradient-to-t from-white/90 to-transparent text-slate-900">
            <div className="flex items-center gap-3">
              <span className="text-sm bg-white px-2 py-1 rounded border border-slate-200">Step {Math.min(idx + 1, stepList.length)} / {stepList.length}</span>
              <span className="text-lg font-medium">{status}</span>
            </div>
          </div>
        </div>

        {/* Debug panel */}
        {debugOnRef.current && (
          <div className="mt-3 text-xs bg-slate-50 border text-gray-500 border-slate-200 rounded-xl p-3 grid grid-cols-2 gap-2">
            <div><b>PAD overall:</b> {(padState.overall * 100 | 0)}%</div>
            <div><b>Reasons:</b> {padState.reasons.join(', ') || '—'}</div>
            <div><b>zSpread:</b> {padState.components.zSpread.toFixed(5)}</div>
            <div><b>noseDepth:</b> {padState.components.noseDepth.toFixed(5)}</div>
            <div><b>motionStd(z):</b> {padState.components.motion.toFixed(5)}</div>
            <div><b>textureVar:</b> {padState.components.texture.toFixed(1)}</div>
            <div><b>Mask.skin%:</b> {(maskDebug.skin*100).toFixed(1)}%</div>
            <div><b>Mask.edges:</b> {maskDebug.edges.toFixed(1)}</div>
            <div><b>Mask.CrVar:</b> {maskDebug.crVar.toFixed(1)}</div>
            <div><b>Mask.mean:</b> {maskDebug.mean.toFixed(2)}</div>
            <div><b>Mask.on:</b> {maskDebug.on ? 'YES' : 'NO'}</div>
            <div><b>Screen.planar:</b> {screenDebug.planar.toFixed(2)}</div>
            <div><b>Screen.resid(px):</b> {screenDebug.resid.toFixed(2)}</div>
            <div><b>Screen.flicker:</b> {screenDebug.flicker.toFixed(2)}</div>
            <div><b>Screen.bezel:</b> {screenDebug.bezel.toFixed(2)}</div>
          </div>
        )}
      </div>

      {/* Right panel */}
      <div className="col-span-12 lg:col-span-5">
        {rightPanel}
      </div>
    </div>
  )
}
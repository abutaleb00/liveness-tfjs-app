# Liveness TFJS App

React + Tailwind + Vite demo that performs a randomized liveness flow using **@tensorflow-models/face-landmarks-detection** and **@tensorflow/tfjs**.

Tasks (random order): **Turn Left**, **Turn Right**, **Smile**, **Blink**.  
Each step is validated in real time with simple anti‑spoof gates (brightness + motion) before allowing the step.  
After all tasks, the app captures a **neutral** frame and returns a Base64 PNG (and optionally POSTs it to your API).

## Quick Start

```bash
npm i
npm run dev
# open the printed local URL
```

> If you see a webcam permission prompt, allow it. Use good lighting.

## What’s Inside

- `@tensorflow/tfjs` + `@tensorflow/tfjs-backend-webgl`
- `@tensorflow-models/face-landmarks-detection` (MediaPipe FaceMesh via **tfjs runtime**)
- Randomized step order
- Real‑time verification with **EAR** (eyes), **MAR** (mouth), **Yaw**/**Roll**
- Simple anti‑spoofing gates: **brightness** and **micro‑motion** requirement
- **Neutral capture** at the end → Base64 PNG
- Optional `postUrl` prop to POST `{ image: base64, meta: {...} }`

## Tailwind Setup

Already configured with PostCSS. Styles live in `src/styles.css`.

## Integrating

Import the component and pass handlers/URL:

```jsx
<LivenessCapture
  postUrl="https://your.api/verify-face"
  onComplete={(payload) => {
    console.log('Done:', payload.base64)
    // payload contains: base64, completedSteps, baselines, metricsLast, ts
  }}
/>
```

## Thresholds & Notes

- **Blink** is detected by **EAR** drop + reopen.
- **Smile** uses **MAR** relative to neutral baseline — adjust in `thresholds` if needed.
- **Turn Left/Right** uses relative nose‑to‑cheek distances (`yawScore`), normalized by face width.
- **Neutral capture** requires: eyes open, mouth relaxed, yaw/roll near 0.
- **Anti‑spoofing**: brightness and micro‑motion checks are _heuristics_; add stronger checks as needed (e.g., photometric liveness, depth from stereo/IR).

## Production Tips

- Force **WebGL** backend (already set) for speed.
- Consider bounding model FPS (e.g., run every other frame) on low‑end devices.
- You can hard‑pin model versions in `package.json` if desired.
- For stricter spoof prevention, consider server‑side verification or challenge‑response scoring.

---

MIT © 2025

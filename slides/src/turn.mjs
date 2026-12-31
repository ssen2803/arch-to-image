// Frames of a 3D model page, layer after layer by source, for a short animation (final_assets.py turn makes the GIF).
//   node turn.mjs ../model_house.html OUT_DIR [--size 760x470] [--frames 9]
// Runs on the processor (SwiftShader), so it never disturbs a training on the graphics card.
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, mkdtempSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [page, out] = process.argv.slice(2);
const opt = (k, d) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};

const [W, H] = opt('--size', '760x470').split('x').map(Number), N = +opt('--frames', 9);
const CHROME = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/usr/bin/google-chrome',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
].find(existsSync);
const prof = mkdtempSync(path.join(tmpdir(), 'turn-'));
const port = 9850 + Math.floor(Math.random() * 100);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const ch = spawn(
  CHROME,
  [
    '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`, '--hide-scrollbars',
    '--force-device-scale-factor=1', `--window-size=${W},${H}`, '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader', '--no-first-run', 'about:blank'
  ],
  { stdio: 'ignore' }
);
let ws, id = 0;
const wait = new Map();
for (let k = 0; k < 80 && !ws; k++) {
  try {
    const p = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(x => x.type === 'page');
    if (p) {
      ws = new WebSocket(p.webSocketDebuggerUrl);
      await new Promise((a, b) => {
        ws.onopen = a;
        ws.onerror = b;
      });
    }
  } catch {
    ws = null;
  }
  if (!ws) await sleep(200);
}
ws.onmessage = m => {
  const d = JSON.parse(m.data);
  if (d.id && wait.has(d.id)) {
    const [a, b] = wait.get(d.id);
    wait.delete(d.id);
    d.error ? b(new Error(JSON.stringify(d.error))) : a(d.result);
  }
};
const cdp = (method, params = {}) => new Promise((a, b) => {
  const i = ++id;
  wait.set(i, [a, b]);
  ws.send(JSON.stringify({ id: i, method, params }));
});

const ev = async e => {
  const r = await cdp('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};

// only the model and one caption stay on the page
const STYLE = `
  body>main { max-width: none !important; padding: 0 !important; margin: 0 !important }
  main>*:not(#model), .mbar, .msay, .mpins { display: none !important }
  .model canvas { height: ${H}px !important; border: 0 !important; border-radius: 0 !important }
  #cap {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    padding: 9px 16px;
    background: rgba(255, 253, 248, .88);
    font: 600 19px "Segoe UI", Arial, sans-serif;
    color: #2b2620;
    direction: ltr;
    text-align: left;
    display: flex;
    gap: 10px;
    align-items: center;
  }
  #cap i { width: 16px; height: 16px; border-radius: 3px }
`;

// caption of every layer: what is added when it appears
const TEXT = {
  1: 'What the excavation found',
  6: 'Outlines measured on a map',
  5: 'What the report says',
  2: 'Walls that the networks propose',
  3: 'Height, roof and openings, from rules',
  4: 'Invented scenery',
  look: 'The reconstruction'
};
let code = 0;

try {
  mkdirSync(out, { recursive: true });
  await cdp('Page.enable');
  await cdp('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await cdp('Page.navigate', { url: pathToFileURL(path.resolve(page)).href });
  for (let k = 0; k < 150 && !(await ev('!!window.model')); k++) await sleep(200);
  await ev(`(() => {
    const s = document.createElement('style');
    s.textContent = ${JSON.stringify(STYLE)};
    document.head.append(s);
    const c = document.createElement('div');
    c.id = 'cap';
    document.body.append(c);
    dispatchEvent(new Event('resize'));
  })()`);
  await sleep(600);
  await ev('model.reset()');
  const { has, rgb, az } = await ev('({has:model.info.has,rgb:model.info.sources,az:model.camera().az})');
  const S = [1, 6, 5, 2, 3, 4].filter(i => has.includes(i));
  const all = [...S, 'look'];
  const total = all.length * N;
  let k = 0;
  await ev(`model.mode(1);${JSON.stringify(S)}.forEach(i=>model.hide(i,true))`);
  for (const s of all) {
    await ev(s === 'look' ? 'model.mode(0)' : `model.hide(${s},false)`);
    const mark = s === 'look' ? '' : `
      const i = document.createElement('i');
      i.style.background = 'rgb(${rgb[s]})';
      c.prepend(i);`;
    await ev(`(() => {
      const c = document.getElementById('cap');
      c.textContent = ${JSON.stringify(TEXT[s])};${mark}
    })()`);
    for (let j = 0; j < N; j++, k++) {
      const u = k / (total - 1);
      await ev(`(async () => {
        model.camera({ az: ${az - 1.1 * (1 - u) ** 2} });
        await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
      })()`);
      const r = await cdp('Page.captureScreenshot', { format: 'png' });
      writeFileSync(path.join(out, `f_${String(k).padStart(3, '0')}.png`), Buffer.from(r.data, 'base64'));
    }
  }
  writeFileSync(path.join(out, 'turn.json'), JSON.stringify({ frames: k, per: N, layers: all }));
  console.log(k, 'frames', all.join(' '));
} catch (e) {
  console.error(String(e));
  code = 1;
}

ch.kill();
await sleep(400);
try {
  rmSync(prof, { recursive: true, force: true });
} catch {
  /* chrome may still hold a lock */
}
process.exit(code);

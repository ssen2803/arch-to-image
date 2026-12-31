// A recorded demonstration of the application, with English captions: for the talk when the live one is not possible,
// and for the README.
// node demo.mjs OUT.mp4 [--site demo_dig] [--pdf ../../08_reconstruction/reports/demo_dig.pdf] [--url
// http://127.0.0.1:8808] [--shots DIR]
// The application must be running and the site must be built. Only sites that were invented for the project may be
// recorded.
// The page is the real one. The pointer and the captions are drawn on top of it. Runs on the processor, so it never
// disturbs a training on the graphics card.
import { spawn, spawnSync } from 'node:child_process';
import { copyFileSync, mkdirSync, writeFileSync, mkdtempSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

const out = path.resolve(process.argv[2]);
const opt = (k, d) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};

const SITE = opt('--site', 'demo_dig');
const URL_ = opt('--url', 'http://127.0.0.1:8808');
const PDF = path.resolve(opt('--pdf', '../../08_reconstruction/reports/demo_dig.pdf'));
const SHOTS = opt('--shots', '');
const [W, H] = [1280, 800];
const DT = .08;
if (!/^(demo_|butler_|trial_)/.test(SITE)) {
  console.error('only a site that was invented for the project, or a public-domain one');
  process.exit(1);
}
const CHROME = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/usr/bin/google-chrome',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
].find(existsSync);
const dir = mkdtempSync(path.join(tmpdir(), 'demo-'));
const prof = path.join(dir, 'profile');
const port = 9950 + Math.floor(Math.random() * 40);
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
  if (r.exceptionDetails)
    throw new Error(e.slice(0, 120) + ': ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
  return r.result.value;
};

const until = async (e, say, tries = 150) => {
  for (let k = 0; k < tries; k++) {
    if (await ev(`!!(${e})`)) return;
    await sleep(200);
  }
  throw new Error('never happened: ' + say);
};

const list = [];
let n = 0, marks = [], clock = 0, at = [W * .5, H * .45];

const shot = async (sec = DT) => {
  const f = `f_${String(n++).padStart(4, '0')}.png`, r = await cdp('Page.captureScreenshot', { format: 'png' });
  writeFileSync(path.join(dir, f), Buffer.from(r.data, 'base64'));
  list.push([f, sec]);
  clock += sec;
};

const paint = () => ev('new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))');
const ease = u => u * u * (3 - 2 * u);

const say = async t => {
  marks.push([Math.round(clock), t]);
  await ev(`document.getElementById('d_cap').textContent=${JSON.stringify(t)}`);
};

const hand = ([x, y]) => ev(
  `(()=>{const h=document.getElementById('d_hand');h.style.left='${x}px';h.style.top='${y}px'})()`
);

/* where: a JS expression that gives an element. part: which point of it, as shares of its width and height */
const spot = async (where, part = [.5, .5]) => {
  const r = await ev(`(() => {
    const e = ${where};
    if (!e) return null;
    const r = e.getBoundingClientRect();
    return [r.left, r.top, r.width, r.height];
  })()`);
  if (!r) throw new Error('nothing at ' + where);
  return [r[0] + r[2] * part[0], r[1] + r[3] * part[1]];
};

const move = async (where, part, k = 9) => {
  const to = Array.isArray(where) ? where : await spot(where, part), a = at;
  for (let i = 1; i <= k; i++) {
    const u = ease(i / k);
    await hand([a[0] + (to[0] - a[0]) * u, a[1] + (to[1] - a[1]) * u]);
    await shot();
  }
  at = to;
};

const press = async (where, act) => {
  await ev(`document
    .getElementById('d_ring')
    .animate(
      [{ opacity: .9, transform: 'scale(.3)' }, { opacity: 0, transform: 'scale(1)' }],
      { duration: 1, fill: 'forwards' }
    )
    .pause()`);
  for (const u of [.25, .6, 1]) {
    await ev(`(() => {
      const r = document.getElementById('d_ring');
      r.getAnimations().forEach(a => a.cancel());
      r.style.opacity = ${.9 * (1 - u)};
      r.style.transform = 'scale(${.3 + .7 * u})';
    })()`);
    await shot(.06);
  }
  await ev(act || `${where}.click()`);
  await paint();
};

const scroll = async (where, top = 14, k = 9) => {
  const [a, b] = await ev(`(() => {
    const e = ${where};
    return [
      scrollY,
      Math.max(
        0,
        Math.min(document.documentElement.scrollHeight - innerHeight, scrollY + e.getBoundingClientRect().top - ${top})
      )
    ];
  })()`);
  if (Math.abs(a - b) < 3) return;
  for (let i = 1; i <= k; i++) {
    await ev(`scrollTo(0,${a + (b - a) * ease(i / k)})`);
    await paint();
    await shot();
  }
};

/* a frame around the thing that the caption talks about */
const box = async (where, sec) => {
  await ev(`(() => {
    const r = ${where}.getBoundingClientRect(), b = document.getElementById('d_box');
    b.style.cssText +=
      ';display:block;left:' + (r.left - 6) + 'px;top:' + (r.top - 6) + 'px;width:' + (r.width + 12) + 'px;height:' +
        (r.height + 12) + 'px';
  })()`);
  await shot(sec);
  await ev(`document.getElementById('d_box').style.display='none'`);
};

/* what is drawn on top of the page: the caption, the pointer with its ring, and the frame */
const STYLE = `
  main { padding-bottom: 110px !important }
  html { scroll-behavior: auto !important }
  #d_cap {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    min-height: 66px;
    z-index: 99998;
    background: rgba(38, 33, 28, .95);
    color: #fff;
    font: 600 25px/1.3 "Segoe UI", Arial, sans-serif;
    direction: ltr;
    text-align: left;
    display: flex;
    align-items: center;
    padding: 8px 30px;
  }
  #d_hand { position: fixed; z-index: 99999; width: 0; height: 0; pointer-events: none }
  #d_hand svg { position: absolute; left: -3px; top: -2px; filter: drop-shadow(0 1px 2px rgba(0, 0, 0, .45)) }
  #d_ring {
    position: absolute;
    left: -26px;
    top: -26px;
    width: 52px;
    height: 52px;
    border-radius: 50%;
    border: 5px solid #e0781a;
    opacity: 0;
  }
  #d_box {
    position: fixed;
    display: none;
    z-index: 99997;
    border: 4px solid #e0781a;
    border-radius: 10px;
    pointer-events: none;
  }
`;
const POINTER = '<div id="d_ring"></div><svg width="30" height="38" viewBox="0 0 15 19">' +
  '<path d="M1 1v14.2l3.7-3.5 2.3 5.6 2.6-1.1-2.3-5.4h5.1z" fill="#fff" stroke="#222" stroke-width="1.1"/></svg>';

const dress = () => ev(`(() => {
  const s = document.createElement('style');
  s.textContent = ${JSON.stringify(STYLE)};
  document.head.append(s);
  for (const [i, h] of [['d_cap', ''], ['d_box', ''], ['d_hand', ${JSON.stringify(POINTER)}]]) {
    const e = document.createElement('div');
    e.id = i;
    e.innerHTML = h;
    e.dir = 'ltr';
    document.body.append(e);
  }
})()`);

const open = async hash => {
  await cdp('Page.navigate', { url: `${URL_}/?rec=${Date.now()}${hash}` });
  await sleep(500);
  await until(`document.readyState==='complete'&&typeof $==='function'`, 'the page loads');
  await dress();
  await hand(at);
};

let code = 0;

try {
  await cdp('Page.enable');
  await cdp('DOM.enable');
  await cdp('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  // 1. the report and the plan, from one PDF
  await open('');
  await until(`$('examples').children.length`, 'the start page');
  await say(
    'The input is an excavation report: a PDF, a Word file, or pasted text. Everything stays on this computer.'
  );
  await scroll(`$('s1')`);
  await shot(2.2);
  await move(`$('files')`, [.85, .5]);
  await press(`$('files')`, '1');
  const o = await cdp('Runtime.evaluate', { expression: `document.getElementById('files')` });
  await cdp('DOM.setFileInputFiles', { files: [PDF], objectId: o.result.objectId });
  await until(`$('texts').children[0].value.length>80`, 'the text of the PDF');
  await until(
    `document.querySelector('#leaf .leaf img')?.complete && document.querySelector('#leaf .leaf img').naturalWidth`,
    'the page with the plan'
  );
  await sleep(300);
  await scroll(`$('texts')`, 60);
  await say('The text is read from the file.');
  await box(`$('texts').children[0]`, 2.4);
  await say('The page with the plan is found. The scale bar and the north arrow are read from it.');
  await scroll(`$('leaf')`, 40);
  await shot(2.2);
  const ok = `[...$('leaf').querySelectorAll('button')].find(b=>b.textContent==='זו התוכנית')`;
  if (await ev(`!${ok}.disabled`)) {
    await scroll(ok, 420);
    await move(ok);
    await press(ok);
    await until(`!$('chosen').hidden`, 'the plan is chosen');
    await scroll(`$('chosen')`, 40);
    await shot(2);
  }
  // 2. what was read
  await say('Cut. On this laptop, reading takes about a minute and building about a minute and a half.');
  await shot(2.6);
  await open('#' + SITE);
  await until(`!$('s3').hidden&&VIEW`, 'the site is built');
  await until(`[...document.images].filter(i=>i.loading!=='lazy').every(i=>i.complete)`, 'pictures');
  await say('Every fact keeps the sentence it came from. A wrong one can be switched off.');
  await scroll(`$('s2')`);
  await shot(1.2);
  await move(`document.querySelector('#facts tr td.q')`, [.3, .6]);
  await box(`document.querySelector('#facts tr')`, 2.8);
  if (await ev(`!$('planbox').hidden`)) {
    await say('Blue: walls measured on the plan. Grey: nobody knows, and only there may the networks propose walls.');
    await scroll(`$('planbox')`);
    await shot(3.6);
    /* the line around the excavated ground: the one that is saved with the site, drawn again as a user draws it */
    const ring = await ev(`(PAD.marks.find(k=>k.tool==='dug')||{}).pts||null`);
    if (ring) {
      const b = `document.querySelector('[data-tool=dug]')`;
      await ev(`(()=>{PAD.marks=PAD.marks.filter(k=>k.tool!=='dug');ink()})()`);
      await say('Draw a line around the ground that was excavated. Inside it, an empty place really had no wall.');
      await move(b);
      await press(b);
      const [x0, y0, w] = await ev(`(()=>{const r=PAD.canvas.getBoundingClientRect();return[r.left,r.top,r.width]})()`);
      const P = [...ring, ring[0]].map(([x, y]) => [x0 + x * w, y0 + y * w]);
      const fire = (t, [x, y]) => ev(`(() => {
        const c = PAD.canvas, s = c.setPointerCapture;
        c.setPointerCapture = () => {};
        c.dispatchEvent(
          new PointerEvent('${t}', { bubbles: true, button: 0, pointerId: 1, clientX: ${x}, clientY: ${y} })
        );
        c.setPointerCapture = s;
      })()`);
      await move(P[0]);
      await fire('pointerdown', P[0]);
      const long = P.slice(1).reduce((n, q, i) => n + Math.hypot(q[0] - P[i][0], q[1] - P[i][1]), 0);
      for (let i = 1; i < P.length; i++) {
        const [a, c] = [P[i - 1], P[i]], k = Math.max(1, Math.round(34 * Math.hypot(c[0] - a[0], c[1] - a[1]) / long));
        for (let j = 1; j <= k; j++) {
          at = [a[0] + (c[0] - a[0]) * j / k, a[1] + (c[1] - a[1]) * j / k];
          await hand(at);
          await fire('pointermove', at);
          await shot();
        }
      }
      await fire('pointerup', at);
      await shot(2.4);
    }
  }
  /* the same number in the report and on the plan */
  const tag = `(
    [...document.querySelectorAll('#spots button')].find(b => b.dataset.k === 'L244') ||
      document.querySelector('#spots button')
  )`;
  if (await ev(`!$('locibox').hidden&&!!${tag}`)) {
    const n = await ev(`${tag}.dataset.k`);
    await say(
      `The excavators numbered every place. The number is in the report and on the plan, so a click on ${n} shows ` +
      'what the report says.'
    );
    await scroll(`$('locibox')`, 14);
    await shot(1.6);
    await move(tag);
    await press(tag);
    await box(`document.querySelector('#says .on')`, 3.6);
    /* the same number on the model: the list has already marked it there. The numbers are off while the layers are
       shown */
    const pin = `[...document.querySelectorAll('#model .mpins button')]
      .find(b => b.textContent === ${JSON.stringify(n)} && !b.hidden)`;
    if (await ev(`!!${pin}`)) {
      await say(
        'The same number stands at its place on the 3D model, with the sentence of the report.' +
          (
            await ev('VIEW.info.places.some(p=>p.kind==="stairs")&&VIEW.info.places.some(p=>p.kind==="cistern")')
              ? ' So do the stairs and the cistern.'
              : ''
          )
      );
      await scroll(`$('modelbox')`, 10);
      await move(pin, [.5, .8]);
      await box(`document.querySelector('#model .pcard')`, 3.4);
    }
    await ev(`(() => {
      const l = [...document.querySelectorAll('#model .mbar>label')].find(l => l.querySelector('input[type=checkbox]'));
      l && l.querySelector('input').click();
      const c = document.querySelector('#model .pcard');
      if (c) c.hidden = true;
    })()`);
  }
  // 3. the model, layer after layer
  await scroll(`$('modelbox')`, 10);
  const { has, az } = await ev('({has:VIEW.info.has,az:VIEW.camera().az})');
  const S = [1, 6, 5, 2, 3, 4].filter(i => has.includes(i));
  const all = [1, 2, 3, 4, 5, 6].filter(i => has.includes(i));
  const CAP = {
    1: 'Blue: what the excavation found.',
    6: 'Purple: outlines measured on a map.',
    5: 'Green: what the report says.',
    2: 'Orange: walls that the two networks propose. Darker means more likely.',
    3: 'Sand: height, roof and openings, from rules with a source.',
    4: 'Grey-green: invented scenery, marked as such.'
  };
  const tick = (i, on) => ev(`(() => {
    const b =
      [...document.querySelectorAll('#model .mbar label input[type=checkbox]')][${JSON.stringify(has)}.indexOf(${i})];
    if (b.checked !== ${on}) b.click();
  })()`);
  const by = i => `document.querySelectorAll('#model .mbar .mgrp')[0].children[${i}]`;
  await say('The 3D model. It can be turned, cut at any height, and coloured by source.');
  await shot(1.6);
  await move(by(1));
  await press(by(1));
  await shot(1.4);
  for (const i of all) await tick(i, false);
  let k = 0;
  const N = 15, total = S.length * N;
  for (const i of S) {
    await tick(i, true);
    await say(CAP[i]);
    for (let j = 0; j < N; j++, k++) {
      await ev(`VIEW.camera({az:${az - 1.1 * (1 - k / (total - 1)) ** 2}})`);
      await paint();
      await shot(j ? DT : .3);
    }
    await shot(1.1);
  }
  // 4. how likely is one proposed wall: the widest dark orange patch in the picture, then one real click on it
  await tick(3, false);
  await tick(4, false);
  const low = await ev('VIEW.camera().el');
  for (let j = 1; j <= 10; j++) {
    await ev(`VIEW.camera({el:${low + (.85 - low) * ease(j / 10)}})`);
    await paint();
    await shot();
  }
  const view = await ev(`(() => {
    const r = document.querySelector('#model canvas').getBoundingClientRect();
    return { x: r.left, y: r.top, width: r.width, height: r.height };
  })()`);
  const pic = await cdp('Page.captureScreenshot', { format: 'png' });
  const p = await ev(`(async () => {
    const b = Uint8Array.from(atob('${pic.data}'), c => c.charCodeAt(0));
    const m = await createImageBitmap(new Blob([b]));
    const c = document.createElement('canvas');
    const W = c.width = ${Math.floor(view.width)};
    const H = c.height = ${Math.floor(view.height)};
    const g = c.getContext('2d');
    g.drawImage(m, ${-view.x}, ${-view.y});

    const d = g.getImageData(0, 0, W, H).data;
    const S = 4;
    const w = W / S | 0;
    const h = H / S | 0;
    const on = (x, y) => {
      const i = ((y * S) * W + x * S) * 4;
      return d[i] > 90 && d[i + 2] < d[i] * .4 && d[i + 1] < d[i] * .68 && d[i + 1] > d[i] * .3;
    };
    const q = [];

    for (let y = 3; y < h - 3; y++)
      for (let x = 3; x < w - 3; x++)
        if (on(x, y)) {
          let n = 0;
          for (let i = -3; i < 4; i++) for (let j = -3; j < 4; j++) n += on(x + i, y + j);
          q.push([n - Math.hypot(x / w - .5, y / h - .5) * 6, x * S + ${view.x}, y * S + ${view.y}]);
        }
    q.sort((a, b) => b[0] - a[0]);
    for (const [, x, y] of q.filter((_, i) => i % 7 === 0).slice(0, 8)) {
      const k = VIEW.pick(x, y);
      if (k && k.src === 2 && k.share != null) return [x, y];
    }
    return null;
  })()`);
  if (!p) console.error('no proposed wall was found to click on');
  if (p) {
    await say(
      'Click a proposed wall: the program says how often a wall like this was really there, in a test on real ' +
      'buildings.'
    );
    await move(p);
    await press('', `(() => {
      const c = document.querySelector('#model canvas');
      const o = { clientX: ${p[0]}, clientY: ${p[1]}, pointerId: 1, bubbles: true };
      const s = c.setPointerCapture;
      c.setPointerCapture = () => {};
      c.dispatchEvent(new PointerEvent('pointerdown', o));
      c.dispatchEvent(new PointerEvent('pointerup', o));
      c.setPointerCapture = s;
    })()`);
    await box(`document.querySelector('#model .msay')`, 3.6);
  }
  await tick(3, true);
  await tick(4, true);
  await ev(`${by(0)}.click()`);
  await paint();
  await say('The reconstruction. It is one of several options, not the site as it was.');
  await shot(2.4);
  const eight = `$('built').querySelector('.pick')`;
  if (await ev(`!!${eight}`)) {
    await say('Eight different proposals. Whoever knows the site can pick another one, and it is built.');
    await scroll(eight, 40);
    await shot(3);
  }
  const rooms = `[...document.querySelectorAll('#built figure')].find(f => f.querySelector('img[src*="rooms.png"]'))`;
  if (await ev(`!!${rooms}`)) {
    await say(
      'The rooms that the report describes in words, found on the plan.' +
        (
          await ev(`${rooms}.textContent.includes('השם של החדר')`)
            ? ' Under the number: the name that the report gives to the room.'
            : ''
        )
    );
    await scroll(rooms, 40);
    await shot(3);
  }
  /* the certainty map. The frame is there only when the user outlined the excavated ground */
  const map = `[...document.querySelectorAll('#built figure')].find(f => f.querySelector('img[src*="sure.png"]'))`;
  if (await ev(`!!${map}&&${map}.textContent.includes('מסגרת הכהה')`)) {
    await say(
      'Darker orange: more likely. The dark frame: where digging another 5 by 5 metres should teach the most about ' +
      'the plan.'
    );
    await scroll(map, 14);
    await box(map, 3.6);
  }
  const rule = `[...document.querySelectorAll('#built figure')].find(f => f.querySelector('img[src*="ruled.png"]'))`;
  if (await ev(`!!${rule}`)) {
    await say(
      'One more proposal, without the networks: the found walls, extended in straight lines. On 12 plans of real ' +
      'excavations this rule was at least as good as the two networks.'
    );
    await scroll(rule, 40);
    await shot(3.4);
  }
  // 5. the painting, and what each part of it rests on
  if (await ev(`$('paints').children.length`)) {
    await say(
      'The painting, for the chosen period. The walls come from the model, the look from a sheet with sources.'
    );
    await scroll(`$('paints').children[0]`, 14);
    await shot(3);
    const r = `$('paints').children[0].querySelector('input[type=range]')`;
    if (await ev(`!!${r}`)) {
      await say('Slide: the same view, coloured by source.');
      for (const v of [0, 6, 14, 24, 36, 50, 62, 74, 84, 92, 97, 100]) {
        await ev(`(()=>{const r=${r};r.value=${v};r.dispatchEvent(new Event('input',{bubbles:true}))})()`);
        await paint();
        await shot(.1);
      }
      await shot(2.4);
    }
    /* a second painting: from the ground if there is one, otherwise the next in the list */
    const eye = `[...$('paints').children].find(e=>/_front\\.png/.test(e.querySelector('img')?.src||''))`;
    const low = await ev(`!!${eye}`);
    if (await ev(`$('paints').children.length>1`)) {
      await say(
        low
          ? 'The same house from the ground, as a visitor would see it. The walls stay where they are.'
          : 'Another view or another period. The walls stay where they are.'
      );
      await scroll(low ? eye : `$('paints').children[1]`, 14);
      await shot(3.4);
    }
  }
  await say('At the end: one file with the pictures, the facts with their quotes, and the sources.');
  await scroll(`$('s5')`, 300);
  await shot(3);
  writeFileSync(
    path.join(dir, 'list.txt'),
    list.map(([f, s]) => `file '${f}'\nduration ${s}`).join('\n') + `\nfile '${list[list.length - 1][0]}'\n`
  );
  const q = spawnSync(
    'ffmpeg',
    [
      '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', 'list.txt', '-vf', 'fps=25,format=yuv420p',
      '-c:v', 'libx264', '-preset', 'slow', '-crf', '21', '-map_metadata', '-1', '-movflags', '+faststart', out
    ],
    { cwd: dir, encoding: 'utf8' }
  );
  if (q.status) throw new Error('ffmpeg: ' + (q.stderr || q.error));
  if (SHOTS) {
    mkdirSync(SHOTS, { recursive: true });
    let t = 0;
    for (const [f, s] of list) {
      if (s > 1) copyFileSync(path.join(dir, f), path.join(SHOTS, `t_${String(Math.round(t)).padStart(3, '0')}.png`));
      t += s;
    }
  }
  console.log(`${n} frames, ${Math.round(clock)} seconds`);
  for (const [t, x] of marks) console.log(String(t).padStart(3), x);
} catch (e) {
  console.error(String(e));
  code = 1;
}

ch.kill();
await sleep(400);
try {
  rmSync(dir, { recursive: true, force: true });
} catch {
  /* chrome may still hold a lock */
}
process.exit(code);

// Exercise the offline viewer without inspecting any panel content.
const { chromium } = require("playwright");
const { pathToFileURL } = require("url");
const path = require("path");
const fs = require("fs");
const os = require("os");
const assert = require("assert/strict");
const viewer = path.join(__dirname, "results/audit_route/comparison/index.html");
const target = pathToFileURL(viewer).href;

function testWave(seconds = 8) {
  const frames = 48000 * seconds;
  const wav = Buffer.alloc(44 + frames * 2);
  wav.write("RIFF");
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20); // PCM
  wav.writeUInt16LE(1, 22); // Mono
  wav.writeUInt32LE(48000, 24);
  wav.writeUInt32LE(96000, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(frames * 2, 40);
  return wav;
}

async function testPlayback(page, file) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dugong-review-"));
  try {
    const comparison = path.join(dir, "comparison");
    fs.mkdirSync(path.join(comparison, "audio/centered"), {recursive:true});
    fs.symlinkSync(path.resolve(path.dirname(viewer), "../sheets"), path.join(dir, "sheets"), "dir");
    const html = fs.readFileSync(viewer, "utf8");
    let firstMarked;
    // Supply one clip, one listed clip missing on disk, and an unlisted panel.
    const fixture = html.replace(/(<script type="application\/json" id="payload">)(.*?)(<\/script>)/s,
      (_, open, body, close) => {
        const payload = JSON.parse(body);
        firstMarked = payload.rows.find(row => row.role === "marked").id;
        payload.audioPanels = [750,751,firstMarked];
        return open + JSON.stringify(payload).replaceAll("</", "<\\/") + close;
      });
    const index = path.join(comparison, "index.html");
    fs.writeFileSync(index, fixture);
    fs.writeFileSync(path.join(comparison, "audio/centered/0750.wav"), testWave());
    fs.writeFileSync(path.join(comparison, "audio/0750.wav"), testWave(10));
    fs.writeFileSync(path.join(comparison, "audio/centered", String(firstMarked).padStart(4,"0")+".wav"), testWave());
    await page.goto(pathToFileURL(index).href + "#blind&panel=750");
    const clip = page.locator("#clip");
    assert.equal(await page.locator("audio").count(), 1);
    assert.equal(await clip.getAttribute("controls"), "");
    assert.equal(await clip.getAttribute("preload"), "none");
    assert.equal(await clip.getAttribute("src"), "audio/centered/0750.wav");
    assert.match(await page.locator("#playbackLabel").textContent(), /Centered sound.*judge this clip/);
    for (const id of ["#left","#right","#state","#originBtn","#numbers"]) assert.equal(await page.isVisible(id), false);
    await page.keyboard.press("Space");
    await page.waitForFunction(() => !document.querySelector("#clip").paused && document.querySelector("#clip").readyState >= 2);
    assert.equal(await clip.evaluate(el => el.duration), 8);
    await page.waitForFunction(() => document.querySelector("#clip").currentTime > 0.2);
    await page.keyboard.press("Space");
    assert(await clip.evaluate(el => el.paused));
    await page.keyboard.press("Space");
    await page.keyboard.press("p");
    await page.fill("#notes", "Playback continues");
    await page.setInputFiles("#file", file);
    await page.waitForFunction(() => document.querySelector("#alert").textContent.includes("Imported"));
    assert(await clip.evaluate(el => !el.paused && el.currentTime > 0.2));
    assert.equal(await page.inputValue("#notes"), "Playback continues");
    await page.click("#switchClip");
    await page.waitForFunction(() => document.querySelector("#clip").duration === 10);
    assert.equal(await clip.getAttribute("src"), "audio/0750.wav");
    assert.match(await page.locator("#playbackLabel").textContent(), /Wider context.*reference only/);
    assert(await clip.evaluate(el => !el.paused));
    await page.click("#switchClip");
    await page.waitForFunction(() => document.querySelector("#clip").duration === 8);
    assert.equal(await clip.getAttribute("src"), "audio/centered/0750.wav");
    await page.click("#switchClip");
    await page.click("#next");
    assert.equal(await clip.getAttribute("src"), "audio/centered/0751.wav");
    assert(await clip.evaluate(el => el.paused && el.currentTime === 0));
    await clip.evaluate(el => el.play().catch(() => {}));
    await page.locator("#noAudio").waitFor({state:"visible"});
    assert.match(await page.locator("#noAudio").textContent(), /No audio available/);
    await page.click("#switchClip");
    await page.locator("#noAudio").waitFor({state:"visible"});
    assert.match(await page.locator("#noAudio").textContent(), /No wider-context audio/);
    await page.click("#next");
    assert.equal(await clip.getAttribute("src"), null);
    assert(await page.isVisible("#noAudio"));
    await page.fill("#recordID", "750");
    await page.locator("#goto button").click();
    await clip.evaluate(el => el.play());
    await page.click("#blind");
    assert(await clip.evaluate(el => !el.paused));
    await page.selectOption("#subset","last");
    assert(await clip.evaluate(el => !el.paused));
    await page.selectOption("#subset","marked");
    assert(await clip.evaluate(el => el.paused && el.currentTime === 0));
    await clip.evaluate(el => el.play());
    await page.selectOption("#side","new");
    assert.equal(await page.locator("#position").textContent(), "0 panels");
    assert.equal(await clip.getAttribute("src"), null);
    assert(await clip.evaluate(el => el.paused && el.currentTime === 0));
    assert.equal(await page.isVisible("#playback"), false);
  } finally {
    fs.rmSync(dir, {recursive:true, force:true});
  }
}
(async () => {
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1350,height:1000}, acceptDownloads:true});
    const issue = [];
    page.setDefaultTimeout(4000);
    page.on("pageerror", e => issue.push(e.message));
    page.on("request", r => { if (/^https?:/.test(r.url())) issue.push(r.url()); });
    await page.goto(target + "#blind&panel=750");
    const txt = s=>page.locator(s).textContent();
    assert.equal(await txt("#panel"), "Panel 750");
    assert.equal(await page.isVisible("#numbers"),false);
    assert.equal(await page.isVisible("#left"),false);
    await page.keyboard.press("p");
    await page.fill("#notes","Independent review test ✓");
    await page.reload();
    assert.equal(await page.inputValue("#notes"),"Independent review test ✓");
    assert.equal(await page.getAttribute('[data-code=P]:is(button)',"aria-pressed"),"true");
    const dl=page.waitForEvent("download");
    await page.click("#export");
    const download=await dl, file=await download.path();
    const saved=JSON.parse(fs.readFileSync(file,"utf8"));
    assert.equal(saved.ratings["750"].code,"P");
    assert.equal(saved.schema,"dugong-route-owner-v1");
    const sheetHash = await page.locator("#payload").evaluate(el => JSON.parse(el.textContent).metrics.inputs.sheets);
    assert.equal(saved.sheet_sha256,sheetHash);
    assert.equal(await page.evaluate(key => localStorage.getItem(key) !== null, saved.schema+"-"+sheetHash),true);
    assert.equal(Object.keys(saved.ratings).length,1);
    await page.evaluate(()=>localStorage.clear());
    await page.reload();
    assert.equal(await page.inputValue("#notes"),"");
    await page.setInputFiles("#file",file);
    await page.waitForFunction(()=>document.getElementById("notes").value.includes("✓"));
    await page.click("#blind");
    await page.locator("button[data-mode=priority]").click();
    assert.equal(await txt("#position"),"1 of 90 in view");
    await page.click("#originBtn");
    assert.match(await txt("#origin"),/Switch only|Context only/);
    await page.click("#reset");
    await page.selectOption("#subset","last");
    assert.equal(await txt("#position"),"1 of 259 in view");
    await page.click("#reset");
    await page.locator("#tables summary").click();
    await page.click('button[data-votes="CP"]');
    assert.equal(await txt("#position"),"1 of 239 in view");
    await page.click("#reset");
    await page.selectOption("#group","june_b2_short");
    await page.selectOption("#side","new");
    assert.equal(await txt("#position"),"1 of 48 in view");
    await page.click("#blind");
    await page.setViewportSize({width:390,height:844});
    // Crop geometry from the saved five-by-five GridSpec. Validate the
    // selected axes are visible and the adjacent axes are outside the crop.
    for(const n of [0,514,1008]){
      await page.fill("#recordID",String(n));
      await page.locator("#goto button").click();
      assert.equal(await txt("#panel"),"Panel "+n);
      await page.locator("#im").evaluate(im=>im.decode());
      const pos=await page.evaluate(()=>{
        const im=document.querySelector("#im");
        const a=im.getBoundingClientRect(),b=im.parentElement.getBoundingClientRect();
        return [(b.left-a.left)/a.width,(b.top-a.top)/a.height,
              (b.right-a.left)/a.width,(b.bottom-a.top)/a.height,
              document.documentElement.scrollWidth<=innerWidth+1];
      });
      const [l,t,r,b,ok]=pos;
      const w=.966/5.68, h=.97/6, x=.027+(n%5)*1.17*w, y=.02+Math.floor(n%25/5)*1.25*h;
      assert(ok && l<=x && t<=y && r>=x+w && b>=y+h, JSON.stringify({pos,n,x,y,w,h}));
      assert(r<x+w*1.17 && b<y+h*1.25);
    }
    await page.click("#prev");
    assert.equal(await txt("#panel"),"Panel 1007");
    await page.keyboard.press("ArrowRight");
    assert.equal(await txt("#panel"),"Panel 1008");
    if (process.argv.includes("--no-audio")) {
      assert.equal(await page.locator("audio").count(),0);
      assert.equal(await page.locator("#playback").count(),0);
    } else {
      await testPlayback(page,file);
    }
    assert.deepEqual(issue,[]);
    console.log("PASS · offline desktop and mobile · controls, filters, alignment, notes, import/export, and playback when enabled");
  } finally {
    await browser.close();
  }
})().catch(err=>{ console.error(err); process.exitCode=1; });

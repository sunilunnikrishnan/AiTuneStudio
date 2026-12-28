// AiTuneStudio's desktop app: starts the bundled engine, shows the studio in a window, and stops everything on quit.
//
// Inside the packed app the engine is Contents/Resources/engine (its own Python, code and tools). Run from the code
// folder (`npm start`), it uses the repository's .venv instead. Everything the person makes goes in
// ~/Library/Application Support/AiTuneStudio (Electron's userData for this app).
const { app, BrowserWindow, Menu, dialog, session, shell, systemPreferences } = require('electron')
const { spawn } = require('node:child_process')
const crypto = require('node:crypto')
const fs = require('node:fs')
const path = require('node:path')

app.setName('AiTuneStudio')
if (process.env.AITUNE_TEST_DATA) app.setPath('userData', process.env.AITUNE_TEST_DATA)  // tests use a scratch folder
const DATA = app.getPath('userData')               // ~/Library/Application Support/AiTuneStudio
const PACKED = app.isPackaged
const ENGINE = PACKED ? path.join(process.resourcesPath, 'engine') : path.resolve(__dirname, '..')
const PYTHON = PACKED ? path.join(ENGINE, 'python/bin/python3.12') : path.join(ENGINE, '.venv/bin/python')
const CWD = PACKED ? path.join(ENGINE, 'app') : ENGINE
const TOOLS = PACKED ? path.join(ENGINE, 'bin') : path.join(__dirname, 'vendor/tools/bin')
const TOKEN = crypto.randomBytes(24).toString('base64url')

let engine = null, win = null, quitting = false

if (!app.requestSingleInstanceLock()) app.quit()
app.on('second-instance', () => { if (win) { if (win.isMinimized()) win.restore(); win.focus() } })

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function startEngine() {
  fs.mkdirSync(DATA, { recursive: true })
  fs.rmSync(path.join(DATA, 'engine.json'), { force: true })   // a stale file from an engine that died
  const log = fs.openSync(path.join(DATA, 'engine-output.log'), 'w')
  const env = { HOME: process.env.HOME, USER: process.env.USER, TMPDIR: process.env.TMPDIR, LANG: 'en_US.UTF-8',
    PATH: [TOOLS, '/usr/bin', '/bin', '/usr/sbin', '/sbin'].join(':'),
    AITUNE_DATA: DATA, AITUNE_TOKEN: TOKEN, PYTHONNOUSERSITE: '1', PYTHONDONTWRITEBYTECODE: '1', HF_HUB_DISABLE_TELEMETRY: '1' }
  // detached: the engine gets its own process group, so quitting can stop it and everything it started (the assistant)
  engine = spawn(PYTHON, ['-m', 'server', '--exit-with', String(process.pid)], { cwd: CWD, env, stdio: ['ignore', log, log], detached: true })
  const pid = engine.pid
  engine.on('exit', (code) => {
    engine = null
    try { process.kill(-pid, 'SIGTERM') } catch {}   // if the engine died, stop what it started (the assistant)
    if (!quitting && win) win.loadURL(page('AiTuneStudio stopped', `Part of the app stopped (code ${code}). Its log is in ${DATA}.`, true))
  })
}

async function waitForEngine() {
  const deadline = Date.now() + 120000
  while (Date.now() < deadline) {
    if (!engine) throw new Error('The engine stopped while starting. See engine.log in ' + DATA)
    try {
      const { port } = JSON.parse(fs.readFileSync(path.join(DATA, 'engine.json'), 'utf8'))
      const r = await fetch(`http://127.0.0.1:${port}/api/health`, { headers: { 'X-AiTune-Token': TOKEN } })
      if (r.ok) return port
    } catch { /* not yet */ }
    await sleep(300)
  }
  throw new Error('AiTuneStudio took too long to start. See engine.log in ' + DATA)
}

function stopEngine() {
  const e = engine
  if (!e) return Promise.resolve()
  const group = (sig) => { try { process.kill(-e.pid, sig) } catch {} }   // the engine and its children
  return new Promise((resolve) => {
    const t = setTimeout(() => { group('SIGKILL'); resolve() }, 8000)
    e.once('exit', () => { clearTimeout(t); setTimeout(() => { group('SIGKILL'); resolve() }, 300) })   // anything left in the group
    group('SIGTERM')
  })
}

function page(title, text, error) {
  const html = `<!doctype html><meta charset="utf-8"><style>body{margin:0;height:100vh;display:grid;place-items:center;
    background:#0f1115;color:#e8ebf1;font-family:-apple-system,sans-serif;text-align:center}h1{font-size:22px;margin:0 0 8px}
    p{color:#8a93a6;max-width:520px}.s{width:28px;height:28px;border:3px solid #2a2f3a;border-top-color:#7c5cff;border-radius:50%;
    animation:r .8s linear infinite;margin:0 auto 18px}@keyframes r{to{transform:rotate(360deg)}}</style>
    <div>${error ? '' : '<div class="s"></div>'}<h1>${title}</h1><p>${text}</p></div>`
  return 'data:text/html;charset=utf-8,' + encodeURIComponent(html)
}

function menu() {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: 'AiTuneStudio', submenu: [
      { label: 'About AiTuneStudio', click: () => win && win.webContents.executeJavaScript("document.getElementById('aboutBtn')?.click()") },
      { type: 'separator' },
      { label: 'Show my files in Finder', click: () => shell.openPath(DATA) },
      { type: 'separator' }, { role: 'hide' }, { role: 'hideOthers' }, { role: 'unhide' }, { type: 'separator' }, { role: 'quit' } ] },
    { role: 'editMenu' },
    { label: 'View', submenu: [{ role: 'reload' }, { role: 'togglefullscreen' }, { type: 'separator' }, { role: 'toggleDevTools' }] },
    { role: 'windowMenu' },
  ]))
}

app.whenReady().then(async () => {
  menu()
  win = new BrowserWindow({ width: 1440, height: 900, minWidth: 1000, minHeight: 680, backgroundColor: '#0f1115',
    title: 'AiTuneStudio', titleBarStyle: 'default', webPreferences: { contextIsolation: true, sandbox: true } })
  win.loadURL(page('Starting AiTuneStudio…', 'One hum away from a song.'))
  // Links such as the About page's credits open in the browser, never inside the app
  win.webContents.setWindowOpenHandler(({ url }) => { if (/^https?:\/\//.test(url)) shell.openExternal(url); return { action: 'deny' } })
  win.webContents.on('will-navigate', (e, url) => { if (!url.startsWith('http://127.0.0.1:')) { e.preventDefault(); shell.openExternal(url) } })
  // The microphone, for "Tap to hum" — only for the app's own page
  session.defaultSession.setPermissionRequestHandler((wc, permission, cb, details) =>
    cb(permission === 'media' && (details.requestingUrl || '').startsWith('http://127.0.0.1:')))
  session.defaultSession.setPermissionCheckHandler((wc, permission, origin) => permission === 'media' && origin.startsWith('http://127.0.0.1:'))
  if (process.platform === 'darwin') systemPreferences.askForMediaAccess('microphone').catch(() => {})
  // Downloads go straight to the Downloads folder and show up in Finder
  session.defaultSession.on('will-download', (e, item) => {
    item.setSavePath(path.join(app.getPath('downloads'), item.getFilename()))
    item.once('done', (ev, state) => { if (state === 'completed') shell.showItemInFolder(item.getSavePath()) })
  })
  try {
    startEngine()
    const port = await waitForEngine()
    await win.loadURL(`http://127.0.0.1:${port}/?t=${TOKEN}`)
  } catch (e) {
    win.loadURL(page('AiTuneStudio could not start', e.message, true))
  }
})

app.on('before-quit', async (e) => {
  if (quitting || !engine) return
  e.preventDefault()
  quitting = true
  await stopEngine()
  app.quit()
})
app.on('window-all-closed', () => app.quit())

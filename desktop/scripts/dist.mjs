// Builds the bundled engine (scripts/engine.sh) and packs the app into dist/AiTuneStudio-<version>.dmg.
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, rmSync } from 'node:fs'
import { join, resolve } from 'node:path'

const here = resolve(import.meta.dirname, '..'), repo = resolve(here, '..')
const run = (program, args) => execFileSync(program, args, { cwd: here, stdio: 'inherit' })
const { version } = JSON.parse(readFileSync(join(here, 'package.json'), 'utf8'))

rmSync(join(here, 'release'), { recursive: true, force: true })
run('sh', ['scripts/engine.sh'])
run('npx', ['electron-builder', '--mac', '-c.artifactName=AiTuneStudio.${ext}'])

const app = join(here, 'release/mac-arm64/AiTuneStudio.app')
run('codesign', ['--verify', '--deep', '--strict', app])
const dmg = join(repo, 'dist', `AiTuneStudio-${version}.dmg`)
mkdirSync(join(repo, 'dist'), { recursive: true })
rmSync(dmg, { force: true })
run('hdiutil', ['convert', '-quiet', 'release/AiTuneStudio.dmg', '-format', 'ULMO', '-o', dmg])  // packed tighter
run('hdiutil', ['verify', '-quiet', dmg])
execFileSync('sh', ['-c', `cd "${join(repo, 'dist')}" && shasum -a 256 "AiTuneStudio-${version}.dmg" > "AiTuneStudio-${version}.dmg.sha256"`])
console.log(dmg)

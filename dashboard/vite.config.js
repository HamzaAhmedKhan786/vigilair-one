import { defineConfig } from 'vite'
import { fileURLToPath } from 'node:url'

const projectRoot = fileURLToPath(new URL('..', import.meta.url))
const proxy = { '/api': process.env.VIGILAIR_PROXY_TARGET || 'http://127.0.0.1:8000' }
export default defineConfig({
  envDir: projectRoot,
  server: { proxy, fs: { allow: [projectRoot] } },
  preview: { proxy },
})

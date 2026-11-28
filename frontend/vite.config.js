import { defineConfig } from 'vite'

const proxy = { '/api': process.env.VIGILAIR_PROXY_TARGET || 'http://127.0.0.1:8000' }
// The console imports shared demo fixtures from ../data, outside the frontend root.
export default defineConfig({ server: { proxy, fs: { allow: ['..'] } }, preview: { proxy } })

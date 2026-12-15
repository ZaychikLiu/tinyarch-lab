import { readdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, passthroughImageService } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

const SITE = 'https://zaychikliu.github.io';
const REPO = 'https://github.com/ZaychikLiu/tinyarch-lab';
const rawBase = process.env.DOCS_BASE || '/tinyarch-lab/docs/';
const base = rawBase.endsWith('/') ? rawBase : `${rawBase}/`;
const rawObservatory =
  process.env.WORKBENCH_URL ||
  process.env.OBSERVATORY_URL ||
  'https://zaychikliu.github.io/tinyarch-lab/';
const observatoryBase = rawObservatory.endsWith('/') ? rawObservatory : `${rawObservatory}/`;
const sidebarObservatoryHref = /^https?:\/\//.test(observatoryBase)
  ? observatoryBase
  : new URL(observatoryBase, SITE).toString();
const ogImageUrl = new URL('og-card.png', new URL(base, SITE)).toString();

function rehypePagefindIgnoreMath() {
  const visit = (node) => {
    if (!node || typeof node !== 'object') return;
    if (node.type === 'element' && node.properties) {
      const cls = node.properties.className;
      const hasMathml = Array.isArray(cls)
        ? cls.includes('katex-mathml')
        : typeof cls === 'string' && cls.split(/\s+/).includes('katex-mathml');
      if (hasMathml || node.tagName === 'math' || node.tagName === 'annotation') {
        node.properties['data-pagefind-ignore'] = 'all';
      }
    }
    if (Array.isArray(node.children)) {
      for (const child of node.children) visit(child);
    }
  };
  return (tree) => {
    visit(tree);
  };
}

const themeSyncScript = `(function(){try{var s=localStorage.getItem('starlight-theme'),l=localStorage.getItem('tinyarch_lab_theme');if(!s&&(l==='light'||l==='dark')){localStorage.setItem('starlight-theme',l);s=l;}else if((s==='light'||s==='dark')&&l!==s){localStorage.setItem('tinyarch_lab_theme',s);}if(s==='light'||s==='dark'){document.documentElement.dataset.theme=s;document.documentElement.style.colorScheme=s;}var sync=function(){var t=document.documentElement.dataset.theme;if(t==='light'||t==='dark'){document.documentElement.style.colorScheme=t;try{localStorage.setItem('tinyarch_lab_theme',t);}catch(e){}}};new MutationObserver(sync).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});window.addEventListener('storage',function(e){if(e.key==='tinyarch_lab_theme'&&(e.newValue==='light'||e.newValue==='dark')){localStorage.setItem('starlight-theme',e.newValue);document.documentElement.dataset.theme=e.newValue;document.documentElement.style.colorScheme=e.newValue;}});}catch(e){}})();`;

const observatoryLangScript = `(function(){try{var baseObservatory=${JSON.stringify(observatoryBase)};var syncObs=function(){var isZh=(document.documentElement.lang||'').toLowerCase().indexOf('zh')===0||location.pathname.indexOf('/zh-cn/')!==-1;var sel='a[data-observatory-link], a[href^="https://zaychikliu.github.io/tinyarch-lab/"], a[href^="/tinyarch-lab/"]';if(baseObservatory&&baseObservatory!=='/tinyarch-lab/'&&baseObservatory!=='https://zaychikliu.github.io/tinyarch-lab/'){sel+=', a[href^="'+baseObservatory+'"]';}var links=document.querySelectorAll(sel);var baseUrl=new URL(baseObservatory,location.origin);var baseIsRel=baseObservatory.indexOf('http://')!==0&&baseObservatory.indexOf('https://')!==0;for(var i=0;i<links.length;i++){var a=links[i];var raw=a.getAttribute('data-base-href')||a.getAttribute('href');if(!raw)continue;var u=new URL(raw,location.origin);if(u.pathname.indexOf('/docs/')!==-1||u.pathname.endsWith('/docs'))continue;a.setAttribute('data-base-href',raw);var target=new URL(u.toString());target.protocol=baseUrl.protocol;target.host=baseUrl.host;target.pathname=baseUrl.pathname;if(isZh){target.searchParams.set('lang','zh');}else{target.searchParams.delete('lang');}a.setAttribute('href',baseIsRel?(target.pathname+target.search+target.hash):target.toString());}};if(document.readyState==='loading'){document.addEventListener('DOMContentLoaded',syncObs);}else{syncObs();}document.addEventListener('astro:page-load',syncObs);}catch(e){}})();`;

function observatoryLocalLinksIntegration() {
  return {
    name: 'tinyarch-lab-observatory-local-links',
    hooks: {
      'astro:build:done': async ({ dir }) => {
        const rootDir = fileURLToPath(dir);
        const walk = async (cur) => {
          const entries = await readdir(cur, { withFileTypes: true });
          for (const entry of entries) {
            const full = join(cur, entry.name);
            if (entry.isDirectory()) {
              await walk(full);
            } else if (entry.isFile() && entry.name.endsWith('.html')) {
              const rel = full.slice(rootDir.length).replaceAll('\\', '/').replace(/^\/+/, '');
              const isZh = rel.startsWith('zh-cn/');
              const targetHref = isZh ? `${observatoryBase}?lang=zh` : observatoryBase;
              const html = await readFile(full, 'utf8');
              const updated = html.replace(
                new RegExp(`(<a\\s+[^>]*?)href="${sidebarObservatoryHref.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}"([^>]*data-observatory-link="true"[^>]*>)`, 'g'),
                `$1href="${targetHref}"$2`
              );
              if (updated !== html) {
                await writeFile(full, updated, 'utf8');
              }
            }
          }
        };
        await walk(rootDir);
      },
    },
  };
}

const group = (label, zh, items, extra = {}) => ({
  label,
  translations: { 'zh-CN': zh },
  items,
  ...extra,
});

export default defineConfig({
  site: SITE,
  base,
  image: { service: passthroughImageService() },
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex, rehypePagefindIgnoreMath],
  },
  integrations: [
    starlight({
      title: 'TinyArch Lab',
      description:
        'Clean-room workbench for small-scale LLM ablations, numerical verification labs, and ML systems.',
      logo: {
        light: './src/assets/logo-light.svg',
        dark: './src/assets/logo-dark.svg',
      },
      favicon: '/favicon.svg',
      social: { github: REPO },
      lastUpdated: false,
      customCss: ['./src/styles/custom.css'],
      head: [
        {
          tag: 'script',
          content: themeSyncScript,
        },
        {
          tag: 'script',
          content: observatoryLangScript,
        },
        {
          tag: 'meta',
          attrs: { property: 'og:image', content: ogImageUrl },
        },
        {
          tag: 'meta',
          attrs: { property: 'og:image:width', content: '1200' },
        },
        {
          tag: 'meta',
          attrs: { property: 'og:image:height', content: '630' },
        },
        {
          tag: 'meta',
          attrs: { name: 'twitter:card', content: 'summary_large_image' },
        },
        {
          tag: 'meta',
          attrs: { name: 'twitter:image', content: ogImageUrl },
        },
      ],
      defaultLocale: 'root',
      locales: {
        root: { label: 'English', lang: 'en' },
        'zh-cn': { label: '简体中文', lang: 'zh-CN' },
      },
      sidebar: [
        {
          label: 'Workbench ↗',
          translations: { 'zh-CN': '交互式实验台 ↗' },
          link: sidebarObservatoryHref,
          attrs: { target: '_self', 'data-observatory-link': 'true' },
        },
        group('Start Here', '开始使用', [
          'getting-started/installation',
          'getting-started/quick-start',
          'getting-started/models-api',
          'getting-started/examples-and-benchmarks',
          'getting-started/data-and-evaluation',
          'getting-started/repository',
        ]),
        group('Protocol', '评测协议', [
          'protocol/overview',
          'protocol/comparison',
          'protocol/versions',
          'protocol/compute',
          'protocol/parity-and-audit',
          'protocol/faq',
        ]),
        group('Methods & Plugins', '方法与插件', [
          'methods/zoo',
          'methods/sources',
          'methods/plugins',
          'methods/linear-and-ssm',
          'methods/sparse-and-kv',
          'methods/looped-and-moe',
          'methods/residual-and-memory',
          'methods/optimizers-and-precision',
        ], { collapsed: true }),
        group('Experiments & Labs', '消融与实验', [
          'experiments/ablations',
          'experiments/verification-labs',
          'experiments/vertical-tracks',
        ], { collapsed: true }),
        group('Scaling & Systems', '规模扩展与系统', [
          'scaling/overview',
          'scaling/t3-protocol',
          'scaling/mup',
          'scaling/contribute',
          'systems/roofline-and-parallelism',
        ], { collapsed: true }),
        group('Arena & Gym', '竞技场与 Gym', [
          'arena/overview',
          'arena/rules',
          'arena/disclosure',
          'arena/gym',
        ], { collapsed: true }),
        group('Results & Evidence', '结果与账本', [
          'results/leaderboard',
          'results/tpu-case-studies',
          'results/schemas',
          'results/evidence',
        ], { collapsed: true }),
        group('Guides', '工程指南', [
          'guides/engineering-playbook',
          'guides/distributed-and-backends',
          'guides/telemetry-and-optimizers',
          'guides/reproduce-and-export',
          'guides/submit-a-result',
          'guides/changing-shared-code',
        ], { collapsed: true }),
        group('Reference', '参考手册', [
          'reference/api',
          'reference/cli',
        ], { collapsed: true }),
        group('Project', '项目', ['roadmap', 'community'], { collapsed: true }),
      ],
    }),
    observatoryLocalLinksIntegration(),
  ],
});

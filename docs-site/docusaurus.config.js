// @ts-check

const {themes: prismThemes} = require('prism-react-renderer');

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: 'Speedtronic',
  tagline: 'GPU-agnostic PyTorch training, built for speed',
  favicon: 'img/speedtronic-logo.png',
  themes: ['@docusaurus/theme-mermaid'],
  url: 'https://speedtronic-docs.pages.dev',
  baseUrl: '/',
  organizationName: 'bench-labs-org',
  projectName: 'Speedtronic',
  trailingSlash: false,
  // Docusaurus resolves links against routes only, so it cannot see files in
  // static/ (such as the documentation PDF). Keep it at 'warn' and let
  // scripts/validate_production.py enforce a stricter rule that also verifies
  // static assets actually exist on disk.
  onBrokenLinks: 'warn',
  onBrokenAnchors: 'warn',
  markdown: {
    mermaid: true,
    hooks: {
      onBrokenMarkdownLinks: 'throw',
    },
  },
  presets: [
    [
      'classic',
      {
        docs: {
          routeBasePath: 'docs',
          sidebarPath: require.resolve('./sidebars.js'),
        },
        blog: false,
        theme: {
          customCss: require.resolve('./src/css/custom.css'),
        },
      },
    ],
  ],
  themeConfig: {
    image: 'img/social-card.png',
    metadata: [{name: 'twitter:card', content: 'summary_large_image'}],
    colorMode: {
      defaultMode: 'dark',
      respectPrefersColorScheme: true,
    },
    navbar: {
      title: 'Speedtronic',
      logo: {alt: 'Speedtronic logo', src: 'img/speedtronic-logo.png'},
      items: [
        {type: 'docSidebar', sidebarId: 'documentation', position: 'left', label: 'Documentation'},
        {to: '/docs/reference/source-inventory', label: 'Source inventory', position: 'left'},
        {href: '/pdf/speedtronic-documentation.pdf', label: 'PDF', position: 'right'},
        {href: 'https://github.com/bench-labs-org/Speedtronic', label: 'Repository', position: 'right'},
      ],
    },
    footer: {
      style: 'dark',
      links: [
        {
          title: 'Learn',
          items: [
            {label: 'Quickstart', to: '/docs/getting-started/quickstart'},
            {label: 'Architecture', to: '/docs/reference/architecture'},
            {label: 'Configuration', to: '/docs/reference/configuration'},
          ],
        },
        {
          title: 'Download',
          items: [
            {label: 'Documentation PDF', href: '/pdf/speedtronic-documentation.pdf'},
          ],
        },
        {
          title: 'Advanced',
          items: [
            {label: 'DumbDiLoCo', to: '/docs/distributed/overview'},
            {label: 'Security and limits', to: '/docs/operations/security-and-limitations'},
            {label: 'Test map', to: '/docs/appendix/test-map'},
          ],
        },
        {
          title: 'Reference',
          items: [
            {label: 'Trainer', to: '/docs/reference/runtime-and-trainer'},
            {label: 'Data API', to: '/docs/reference/data'},
            {label: 'Module inventory', to: '/docs/reference/source-inventory'},
          ],
        },
      ],
      copyright: `Copyright ${new Date().getFullYear()} BenchLabs. Apache-2.0. Cloudflare Pages documentation.`,
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
      additionalLanguages: ['bash', 'json', 'yaml', 'python', 'toml'],
    },
    mermaid: {
      theme: {light: 'base', dark: 'base'},
      options: {
        themeVariables: {
          primaryColor: '#3f5fd7',
          primaryTextColor: '#ffffff',
          primaryBorderColor: '#243b8f',
          lineColor: '#5b7cff',
          secondaryColor: '#eef2ff',
          tertiaryColor: '#f7f9ff',
          fontFamily: 'system-ui, -apple-system, Segoe UI, sans-serif',
        },
      },
    },
  },
};

module.exports = config;

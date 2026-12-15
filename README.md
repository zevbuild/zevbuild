# Zevbuild

Zevbuild is an independent software studio based in Goa, India. This repository contains the studio portal, privacy-first client-side web tools, Cloudflare Pages edge redirects, and SEO/PWA infrastructure.

- **Website:** [zevbuild.pages.dev](https://zevbuild.pages.dev)
- **GitHub organization:** [github.com/zevbuild](https://github.com/zevbuild)
- **Contact:** [zevbuildstudio@gmail.com](mailto:zevbuildstudio@gmail.com)

## What's in this repository?

| Path | Description |
| --- | --- |
| [`index.html`](index.html) | Main Zevbuild website — dark-themed, privacy-first company portal and product showcase |
| [`tools/index.html`](tools/index.html) | Embedded tools catalog and searchable navigation hub |
| [`tools/upi-link-generator/`](tools/upi-link-generator/) | Browser-based UPI payment link generator & QR code creator for Indian payments |
| [`products/zevsafe/`](products/zevsafe/) | ZevSafe zero-trust browser folder vault overview, cryptographic specs, and FAQ page |
| [`products/collegebus/`](products/collegebus/) | CollegeBus student transit scheduler & South Goa route PWA overview and FAQ page |
| [`products/upi-link-generator/`](products/upi-link-generator/) | UPI Link & QR Generator overview, deep-link specs, and FAQ page |
| [`products/zevblock/`](products/zevblock/) | ZevBlock Android Accountability & Anti-Bypass OS product overview, ADB setup, and FAQ page |
| [`products/santmistri/`](products/santmistri/) | Sant Mistri Carpenter woodworking & SQFT rate estimator overview and FAQ page |
| [`llms.txt`](llms.txt) | Concise machine-readable site & product index for AI search engines |
| [`donation/`](donation/) | Studio voluntary UPI contribution page |
| [`t/privacy/`](t/privacy/) & [`t/terms/`](t/terms/) | Official Privacy Policy (Zero-Telemetry / Zero-Knowledge) and Terms of Service |
| [`verify_links_and_assets.py`](verify_links_and_assets.py) | Automated 4-tier link, DOM anchor, and static asset verification crawler harness |
| [`docs/FATHER_OF_MAIN.md`](docs/FATHER_OF_MAIN.md) | Complete guide to the Father-of-Main numbered release, version-sync, and forward-rollback system |
| [`404.html`](404.html), [`robots.txt`](robots.txt), [`sitemap.xml`](sitemap.xml), [`_redirects`](_redirects) | Smart-routing 404 handler, crawler rules, SEO sitemap, and Cloudflare Pages 301 edge redirect map (configurable single-destination forwarding) |

## Ecosystem & External Platforms

- **ZevSafe** ([zevsafe.pages.dev](https://zevsafe.pages.dev)) — Zero-knowledge cryptographic folder vault (`AES-256-GCM` & `PBKDF2-SHA512`).
- **ZevBlock** ([github.com/zevbuild/zevblock](https://github.com/zevbuild/zevblock)) — Hardened Android accountability OS & local DNS sinkhole.
- **CollegeBus** ([collegebus.pages.dev](https://collegebus.pages.dev)) — Real-time civic transit scheduler & offline PWA for South Goa routes.
- **Sant Mistri Carpenter** ([santmistricarpenter.pages.dev](https://santmistricarpenter.pages.dev)) — Production woodworking & SQFT cost estimation web platform built by Zevbuild.

## Run the website locally

From the repository root, start a static HTTP server:

```bash
python -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000).

## Run the verification crawler locally

Verify all internal links, anchors, entry points, and static assets across the repository:

```bash
python verify_links_and_assets.py --local-only
```

For full outbound external link auditing:

```bash
python verify_links_and_assets.py --check-external
```

## Release Management (Father-of-Main)

All production releases to `main` use the **Father-of-Main** numbered release and forward-rollback system (`vYYYY.MM.DD.N`). See [`docs/FATHER_OF_MAIN.md`](docs/FATHER_OF_MAIN.md) for full usage details.

```cmd
.\scripts\setup-hooks.cmd
.\scripts\release.cmd -Message "Describe your release"
.\scripts\history.cmd -CheckLive
```

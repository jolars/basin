# Website hosting

Cloudflare Workers serves the prerendered VitePress site at <https://basin.rs/>.
`web/wrangler.jsonc` deploys `web/build/` as static assets alongside the Worker.
The `www.basin.rs` domain redirects to the apex domain, preserving paths and
query strings. Cloudflare canonicalizes page URLs with trailing slashes and
serves `404.html` with a 404 status for unknown paths.
[Static redirects](https://developers.cloudflare.com/workers/static-assets/redirects/)
in `web/src/public/_redirects` preserve retired page URLs.

`pnpm build` writes an `index.md` beside each page's `index.html`, using the
rendered `<main>` content. The Worker serves that file when a page request
includes `Accept: text/markdown`. Both representations include `Vary: Accept`.
The Worker runs before asset routing so matching HTML assets do not bypass
negotiation. All content comes from the `ASSETS` binding.

## Development and deployment

From `web/`, run:

```sh
pnpm build
pnpm test:markdown
pnpm deploy:check
pnpm preview:worker
```

`preview:worker` runs the built site in Cloudflare's local runtime. `pnpm dev`
still runs the VitePress development server. After building, `pnpm deploy` uploads
the Worker and assets together; it requires Wrangler authentication or a
`CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` in the environment. Production
builds must leave `BASIN_BASE_PATH` unset.

The [Website workflow](../../.github/workflows/web.yml) deploys only a stable
`vMAJOR.MINOR.PATCH` release marked Latest on GitHub. It uploads the checked
site from the build job, then rechecks Latest before deploying the Worker and
assets in the `cloudflare-workers` environment.

Configure these GitHub Actions settings before deploying.

- Secret `CLOUDFLARE_API_TOKEN`: Workers Scripts Edit for the hosting account,
  plus Workers Routes Edit and Zone Read for the `basin.rs` zone.
- Variable `CLOUDFLARE_ACCOUNT_ID`: the hosting account ID.

The token must support the custom domains declared in `wrangler.jsonc`. The
[Cloudflare custom-domain documentation](https://developers.cloudflare.com/workers/configuration/routing/custom-domains/)
explains domain setup and existing DNS conflicts.

## Production

The site moved from GitHub Pages to Workers on October 5, 2026, using the
v1.15.1 site sources. Both custom domains point to `basin-web`. Keep the hosting
configuration and workflow synchronized across `main`, `v1`, and `v3`.

To redeploy, dispatch Website on a release branch with `release_tag` set to the
current stable tag. The workflow builds the tagged site's sources with the
selected branch's hosting tools. Leave the input empty to build and check the
selected branch without deploying. You can also dispatch directly from tags
that include the Workers workflow.

Check HTML, Markdown, redirects, and missing pages:

```sh
curl -i https://basin.rs/guide/
curl -i -H 'Accept: text/markdown' https://basin.rs/guide/
curl -I https://basin.rs/guide
curl -I https://www.basin.rs/guide/
curl -I https://basin.rs/does-not-exist/
```

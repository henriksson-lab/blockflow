# Blockflow documentation sources

This directory contains a Quarto website. GitHub Actions renders and deploys the
site; generated HTML is not checked in. The editorial and implementation plan
is [PLAN.md](PLAN.md).

## Preview and checks

Use Quarto 1.7.30 (the version pinned in the workflow):

```bash
python3 scripts/check_website.py
quarto preview website
```

These commands run from the repository root. Preview is optional for authors;
GitHub Actions renders changes and checks the generated local links. To perform
the same build locally into the ignored output directory:

```bash
quarto render website
python3 scripts/check_website.py --html website/_site
```

Quarto sources and Mermaid figures do not execute image-processing examples.
Any Rust command added to a page must use `--release`. Add an operation's module
to `operations/inventory.json` and write its topic entry when extending the
library; the source check detects missing public `src/ops` modules.

## GitHub Pages setup

In the repository's **Settings → Pages → Build and deployment**, select
**GitHub Actions** as the source. The `Documentation website` workflow builds
pull requests and pushes; deployment runs only from `main`. It uploads the
rendered artifact directly to Pages, with no generated branch or local render
required. The configured URL is <https://henriksson-lab.github.io/blockflow/>.

The workflow needs the standard `github-pages` environment to allow deployment
from `main`; GitHub may create that environment on the first deployment. Site
setup and the first remote deployment are separate from writing these sources.

## Authoring

Use descriptive page titles and short topic sections. Figures should explain
geometry, execution or a tradeoff, with their source kept editable. Link to
`.qmd` files within the site; Quarto rewrites them to HTML. Link repository code
and detailed records through the GitHub repository URL. Existing design records
can contain superseded proposals: check the current implementation before using
them as the explanation of present behavior.

## Linking Rust APIs

Link each prose mention of a Blockflow struct, enum, trait or type alias to its
source definition on GitHub, including repeated mentions and qualified names
such as constructors. Use a line anchor when the definition is known. Preserve
ordinary Rust syntax inside code fences. The website checker rejects unlinked
inline-code references to public library types and out-of-range source anchors.

When explaining a dependency or execution choice, include the reason it exists,
a concrete example, the operations that use it, and its implementation limits.
A type name or signature alone is not an explanation of the design.

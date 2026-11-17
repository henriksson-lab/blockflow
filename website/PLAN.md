# Blockflow documentation website plan

## Purpose and scope

Build a GitHub Pages documentation website covering basic use, every available
image operation, and the design of Blockflow. The first pass prioritises concrete
content and explanatory figures. A second pass will improve cross-references,
consistency and presentation. This is software documentation organised by topic.

Use the Quarto website at `course/quantbio-3MB00A` as the visual reference:
Cosmo theme, docked searchable left navigation, bold section headings and colored
section accents. Keep explanations in ordinary pages, without slides or quizzes.
Keep pages concise initially: explain the idea, show a figure or example, state
relevant limits, and link to implementation details.

## Site structure

- **Start here:** purpose, installation/features, first pipeline, OME-Zarr input/output.
- **Using Blockflow:** assembly, multiple inputs, blocks and memory, running and
  monitoring, troubleshooting.
- **Operations:** complete module inventory grouped by topic, including public
  image-processing APIs outside `ops`; distinguish planned operations, resident
  helpers, feature requirements and dependency shapes.
- **Design:** data model, halos, planning, fusion, scheduler, memory/storage,
  global dependencies, iteration, parallel execution and correctness.
- **Examples:** task-oriented introductions to existing runnable examples.
- **Reference:** API/source navigation, glossary, configuration, benchmarks and
  deeper design records.

## Design figures

| Page | Figures to establish |
| --- | --- |
| Data model | Pipeline operations becoming phases and block tasks |
| Halos | Core/read/trustworthy regions; backward dependencies; asymmetric reach; true boundaries |
| Planning | Fixed geometry versus dynamic execution; different grids and source footprints |
| Fusion | Composed chain versus stored phase boundaries; buffer lifetimes and redundant halo work |
| Scheduler | Ready tasks, worker execution, memory admission and completion |
| Memory and storage | Buffers, scratch, source/cache workspace and materialised intermediates |
| Global dependencies | Local neighborhoods versus whole axes, barriers and reductions |
| Iteration | Substages, state buffers, synchronization and dirty blocks |
| Parallel execution | Blocks versus intra-block work, CPU/GPU placement and distributed reads |
| Correctness | Exact ownership, seam consistency and permitted policy changes |

Prefer editable Mermaid diagrams and SVG illustrations. Use reproducible plots
for measured tradeoffs; do not invent performance data. Interactive explanations
can follow once the static figures and definitions are sound.

## Editorial and technical rules

Explain the current implementation. Existing design notes are useful evidence,
but some combine old proposals with later corrections. Preserve those records
and link them as detail rather than copying their chronology into the website.
In particular, distinguish composing operations within a phase from inter-phase
storage and scheduler priority. Do not call block-major visit order fusion.
State whole-volume and distributed limitations beside the relevant algorithms.

Commands use Rust release builds. The website builds without executing Rust,
Python or R examples. Examples should use real APIs; complete snippets need
validation before being called runnable. No new image ops are part of this work.

## Delivery stages and parallel ownership

1. **Skeleton and saved plan:** parent owns this plan, home, Quarto configuration,
   theme, reference pages, deployment and validation tools.
2. **Parallel first drafts:** one worker owns `design/`, one owns `operations/`,
   and one owns `start/`, `using/` and `examples/`. Write substantive content now;
   do not wait for perfect cross-links.
3. **Integration:** assemble explicit sidebar, verify coverage and local links,
   render to temporary output and inspect representative pages and figures.
4. **Deployment:** GitHub Actions renders from source and uploads a Pages artifact.
   Pull requests validate/build; only the default branch or an explicit dispatch
   on it deploys. No rendered HTML, generated assets or `gh-pages` branch required.
5. **Later editorial pass:** strengthen cross-links, review every algorithm entry,
   compile additional snippets, refine figures and mobile navigation, and add
   interactive figures where they explain a real tradeoff.

## Completion criteria for the first pass

- Website source lives under `website/`; generated output stays ignored.
- Every sidebar target has meaningful draft content.
- Every current public `src/ops` module has a catalog entry and topic page.
- Design pages include dependency, fusion and scheduling figures.
- Basic use and existing examples are discoverable.
- Local links and operation coverage pass automatic checks; Quarto renders.
- Workflow performs build and Pages deployment with separate permissions.

## Follow-up review

Check cross-page terminology and figure conventions; expand operation-specific
examples where needed; annotate implementation references with stable revisions
for releases. Decide whether to publish Rust API HTML alongside the site after
reviewing build cost and feature combinations. This first pass links to source
and documents how to build the API locally.

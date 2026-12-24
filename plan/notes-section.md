# Notes section: design and plan (2026-12-12)

**Why:** a place for Yijie's learning notes, to refer back to and to show other people.
**Working mode:** Yijie writes, Claude edits (facts, clarity, citations). Outlines contain questions, not answers.

## Decisions
- One Markdown file per note in `_notes/`, served at `/writing/<file-name>/`. Index at `/writing/`, with an introduction Yijie writes in `writing/index.md`.
- Topics, in order: World models, Reinforcement learning, Imitation learning, VLAs. Only topics with a published note appear.
- Note shape: question, plain-words idea, key equations, what confused me, papers, updated date.
- `published: false` keeps a note off the site. The repo is public, so a pushed draft is still readable on GitHub.
- A note can have a cover: `art` names a drawing in `_includes/art/`, `theme: klein` sets Klein blue and red, `icons` lists the card icons. Notes without them get a plain row.
- Yijie writes in a private laptop editor (`python3 tools/write.py`), not on the live site, so drafts stay off GitHub until pushed.
- Concepts and published papers only. No unpublished KE:SAI results without KE:SAI's agreement.
- First note: world models, comparing the Dreamer, TD-MPC and JEPA lines of work.
- Later: value blow-up from logged data (RL), copying typical behaviour (imitation), following its own reasoning (VLAs).

## Approaches considered
- **Jekyll collection (chosen):** GitHub Pages already runs Jekyll, so a note is one file and nothing needs installing.
- Hand-written HTML per note: no build, but slow to write and equations are awkward.
- Substack or Notion: easy to write in, but separate from the research homepage.

## Steps
- [x] `_config.yml`: notes collection; exclude `plan/` and `tools/` from the public site
- [x] `_layouts/base.html`, `_layouts/note.html`, `_layouts/notes.html`, `writing/index.md`, `notes.css`
- [x] Notes link in the `index.html` menu
- [x] `_notes/world-models.md` outline, unpublished
- [x] Build with github-pages 232, normal and `--unpublished`; check desktop and phone widths, equations, code, table

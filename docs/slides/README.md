# Slides and video

Two decks in Traditional Chinese and one screen recording that explain the workbench to a team.

**Video.** [`ui-walkthrough.mp4`](ui-walkthrough.mp4) (2 min 31 s, 1920×1080, no sound, about 10 MB) plays by itself:
the real UI is on screen, a pointer moves to each control, the part to look at is outlined, and a caption in
Traditional Chinese says what to do. It covers the same three examples as the walkthrough deck. GitHub plays it on
the file's page.

**Decks.** Open a deck's `index.html` in a browser:
right arrow or click for the next step, left arrow to go back, `N` for speaker notes, `F` for full screen. Animations
play when a slide appears.

| Deck | Slides | What it covers |
| --- | --- | --- |
| [`ui-guide/`](ui-guide/index.html) | 12 | The five pages of the UI, how raw data becomes a golden dataset, where each kind of input enters, judge calibration |
| [`walkthrough/`](walkthrough/index.html) | 37 | Three worked examples (simple, medium, complex), each from raw data to reading the metrics: where the files go, which command to run, what to review, how to approve, how to read the table. Then the same three examples in the UI, one step per slide, with the real screen as the background and the control or result to look at outlined |

GitHub shows `index.html` as source. To view a deck, clone the repository and open the file, or serve the folder
(`python -m http.server -d docs/slides`) and browse to it.

## Files

Each deck is `deck.json` (slide order, title, fonts), `deck.css` (shared styles and animations), one HTML fragment per
slide in `slides/`, and the screenshots in `assets/`. `index.html` is generated: after editing a slide, run

```bash
python docs/slides/build.py
```

The fonts load from Google Fonts; offline, the browser falls back to a system font and line breaks can shift.

## About the content

- Numbers on the slides are real output of the commands shown, run against the offline `mock` model and mock judges.
  They demonstrate the workflow and say nothing about any real model.
- The screenshots show the demo data that ships with the repository.
- The commands match the `main` branch at the time the decks and the video were made. The video shows the UI only;
  the command-line steps (`aief ingest`, `aief approve`, `aief import`) are in the decks and in the main README.

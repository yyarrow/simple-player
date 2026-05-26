# gitar-partener

Practice-companion MVP for guitar. Closed loop:

1. Import a **MusicXML** guitar score.
2. Score renders (tab + standard notation, AlphaTab engine).
3. Play along while a metronome ticks and the cursor scrolls at chosen tempo. Your mic is recorded.
4. Replay your recording.
5. Server analyzes the recording against the score (chroma + DTW alignment) and overlays mistake regions and tempo drift on the score.

## Run

From this directory, after installing deps into the project's venv:

```bash
pip install -r requirements.txt
python server.py
# open http://localhost:8124
```

Pick a guitar score (`.musicxml` or `.xml`), set tempo, click **录制并跟弹**, play the passage, stop, then click **分析**.

## Scope (MVP, intentional)

- Input format: MusicXML only. Guitar Pro (`.gp/.gp5/.gpx`) — export to MusicXML in MuseScore/TuxGuitar first. (Adding GP support is v2.)
- Analysis grain: **region-level** ("第 N 小节这段不对" / "拖了 8%"), NOT string/fret-level diagnosis. That needs a real guitar transcription model (omnizart/FretNet), out of MVP scope.
- Difficulty heatmap (v2) and live real-time alignment are out of scope.

## Files

- `index.html` — single-page UI: score picker, tempo slider, transport, record, replay, analysis overlay.
- `server.py` — Flask: serves the page and `POST /analyze`.
- `analysis.py` — score → reference chroma; user WAV → chroma; DTW align; emit mistake regions + tempo drift.
- `requirements.txt` — additive deps beyond the project root venv.

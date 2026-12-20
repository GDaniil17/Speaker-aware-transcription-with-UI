"""Streamlit entry point: `streamlit run app.py` (or ./run.sh, run.bat, make run)."""

from pathlib import Path

from speaker_transcribe.ui.app import main

# Streamlit runs this file as `__main__`; the guard keeps a spawned worker
# process (which re-imports the main module as `__mp_main__`) from starting the UI.
if __name__ == "__main__":
    main(app_dir=Path(__file__).resolve().parent)

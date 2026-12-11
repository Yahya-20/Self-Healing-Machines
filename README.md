# EnginePulse — Self-Healing Machines
Python 3.11 or 3.12 recommended. Unzip, open Terminal in this folder, then run:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Upload matching NASA C-MAPSS train/test/RUL files (TXT, CSV or ZIP). Select the roles manually if needed. Quick mode uses one sampled parameter candidate per model; notebook mode uses three. Both use three engine-level folds and the notebook's 20–100 validation RUL sampling, 125 cap and 46 features. Quick mode still trains all models and can be slow. No pretrained model or dataset is included. Results are held in session memory. For cloud deployment upload these files to a GitHub repository, then use https://share.streamlit.io/ and select app.py. Free hosting may not handle full FD004 training; local execution is recommended. CSV files must follow standard C-MAPSS column order. RUL labels must be in ascending engine ID order. Do not use for real safety-critical decisions.

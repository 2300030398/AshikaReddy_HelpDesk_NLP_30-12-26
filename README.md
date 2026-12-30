# Campus Helpdesk — Student Support Ticket Classifier

A Streamlit web portal that classifies fictional student support messages into four categories (**Technical**, **Attendance**, **Assessment**, and **Schedule**) and recommends the appropriate campus support team.

## Project Structure

- `app.py` — Multi-page Streamlit portal (Home, Analyze Ticket, Bulk Prediction, Dataset Overview, Model Performance, About).
- `train_models.py` — Trains and evaluates both classifiers using the provided `train`, `validation`, and `test` splits and saves metrics to `models/evaluation_metrics.json`.
- `gru_classifier.py` — Pure-NumPy implementation of `Embedding -> GRU (32 units) -> Dense (4, softmax)` with padding mask, BPTT, and Adam optimizer.
- `text_utils.py` — Shared text preprocessing, label encoding, support team mapping, and manual-review rule (`< 60%`).
- `ui_components.py` — Reusable HTML/SVG helpers and neutral Plotly charts.
- `assets/` — Local campus photographs and `styles.css`.
- `data/Student_Helpdesk_Tickets.csv` — 240 fictional, balanced support tickets (60 per category; 160 train / 32 validation / 48 test).
- `models/` — Saved trained model artifacts and evaluation metrics.

## How to Run

1. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
2. Train and evaluate the models:
   ```bash
   python train_models.py
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Notes

- All messages in `Student_Helpdesk_Tickets.csv` are fictional. Do not enter real student records.
- The 60% manual review threshold is an illustrative routing rule, not a calibrated certainty score.

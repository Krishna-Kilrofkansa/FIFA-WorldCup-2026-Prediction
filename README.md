# World Cup Model

![FIFA World Cup 2026 predicted knockout bracket, with Monte-Carlo title probabilities](_processed_outputs/worldcup/bracket_2026.png)

A calibrated machine-learning model for the FIFA World Cup. It rates national
teams from forward-in-time **Elo** and **EA FC / FIFA squad strength**, fits a
calibrated multinomial model for home/draw/away, and runs a **Monte-Carlo**
simulation of the tournament to produce round-by-round advancement and title
odds. It backtests on the 2018 and 2022 World Cups and forecasts the 48-team
2026 bracket, updating live as matches are played.

The guiding principle is **calibration over accuracy**: a model that is right
55% of the time with trustworthy probabilities is more useful than one that is
right 58% of the time but overconfident. Every metric is reported on a
temporally-correct split (train on the past, test on a later tournament), and no
feature uses information that would not exist 60 seconds before kickoff.

## What is inside

| Path | Contents |
| --- | --- |
| `src/worldcup/` | The engine: Elo, features, model, simulation, squads, live update, poster. |
| `src/analysis/evaluation.py` | Log-loss, Brier, RPS, accuracy, and the baseline probabilities. |
| `tests/test_worldcup.py` | Deterministic unit tests for the engine. |
| `_processed_outputs/worldcup/` | Generated results: metrics, predictions, simulations, posters. |
| `data/raw/` | Match history, World Cup data, confirmed squads, flags. |

## How the model works

1. **Elo** (`elo.py`) rates every nation by replaying all international results
   forward in time, with the K-factor scaled by competition importance, a
   goal-difference multiplier, and a host-only home advantage.
2. **Squad strength** (`features.py`, `team_strength.py`, `squads.py`) summarises
   each nation's EA FC / FIFA ratings (top-23, goalkeeper, defence, midfield,
   attack). For 2026 the confirmed 26-man squads are matched to EA FC 26;
   nations EA FC does not cover fall back to a nationality-pool proxy.
3. **Model** (`model.py`) fits a multinomial logistic regression on the rating
   differences, symmetrised so orientation carries no signal, and calibrated
   with sigmoid (Platt) scaling on a temporal tail.
4. **Simulation** (`simulate.py`, `worldcup2026.py`) Monte-Carlos the group stage
   and knockouts (the 2026 bracket follows the official FIFA Annex C
   third-place allocation) to produce title odds.
5. **Live update** (`live.py`) folds played 2026 results into Elo, locks the real
   group points, and re-forecasts the remaining bracket.

## How to Run, Check, and Generate Bracket Diagrams

Follow these steps to set up the environment, run the predictor module, perform testing, check baseline models, and output visual bracket diagrams (both text and PNG image format).

### 1. Environment and Data Setup
1.  **Virtual Environment & Dependencies**: Set up and activate the virtual environment, then install dependencies:
    ```bash
    python -m venv .venv
    
    # On Linux/macOS:
    source .venv/bin/activate
    
    # On Windows (PowerShell):
    .venv\Scripts\Activate.ps1
    
    # On Windows (CMD):
    .venv\Scripts\activate.bat

    pip install -e .[dev]
    ```
2.  **Dataset Dependency**: The model requires the Kaggle player ratings dataset to be placed under `data/raw/fifa/`:
    *   Ensure the player CSVs (e.g., `players_17.csv` through `players_26.csv`) are located in `data/raw/fifa/`.
    *   If using the filtered FIFA 23 dataset (`male_players_filtered_20230113.csv`), make sure it is duplicated across all those filenames.

### 2. Run Unit and Integration Tests
To execute the test suite and verify there is no data leakage, run:
```bash
pytest tests/
```
All 12 tests (including match-level separation, temporal split checks, and model training tests) should pass.

### 3. Run Model Comparison on 2022 World Cup
To train all registered models (linear and XGBoost) along with baseline models (class-prior, Elo-only) on the 2022 tournament data, run:
```bash
python -m src.worldcup.model_comparison --year 2022 --sims 10000
```
This writes the comparison CSV to `_processed_outputs/worldcup/model_comparison_with_baselines_2022.csv`.

### 4. Generate the 2026 Forecast
To run Monte Carlo tournament simulations (e.g., 20,000 iterations) for the 2026 World Cup, run:
```bash
python -m src.worldcup.run_2026 --sims 20000
```
This generates the expected group tables and predicted knockout brackets under `_processed_outputs/worldcup/`:
*   `groups_2026.csv`: Final group standings.
*   `simulation_2026.csv`: Advancement probabilities for all teams.
*   `predictions_2026_bracket.csv`: Predictions for each knockout match.
*   `bracket_2026.html`: Interactive vector bracket visualization.

### 5. Generate and Display Bracket Diagrams (Console & Image)
To view the predicted bracket directly in your console as a tree diagram and export a high-resolution PNG image, run the custom bracket drawer script:
```bash
python draw_bracket.py
```
This performs two actions:
1.  **Console ASCII Tree**: Displays the bracket tree (Round of 32 down to the Champion) with clear connection branches directly in your terminal.
2.  **High-Quality Diagram Image**: Uses Matplotlib to render a high-quality visual tournament tree with colored highlight nodes and saves it as:
    `_processed_outputs/worldcup/bracket_2026.png`

### 6. Live Update (Mid-Tournament, 2026)
After group matches are played, you can fold in the real results and re-forecast the remaining bracket:
```bash
python -m src.worldcup.live
```
Note: The live update requires a `FOOTBALL_DATA_API_KEY` in `.env` (copy `.env.example` as a starting point); without it, the script falls back to the cached snapshot in `data/raw/footballdata_api/`.


## Data

Match history (martj42 internationals, jfjelstul World Cup data), the confirmed
2026 squads (football-data.org), and country flags ship in `data/raw/`. The EA
FC / FIFA player ratings (`data/raw/fifa/players_*.csv`) are **not** committed
because they are large and Kaggle-licensed; see `data/raw/fifa/README.md` for how
to supply them. API keys for the live update go in `.env` (template in
`.env.example`).

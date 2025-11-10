# Cricket Data Directory

This directory contains the cricket batting statistics data used for training the prediction models.

## Files

- `sample_player.json`: Sample player data format for testing predictions
- `updated_odb.csv`: Processed ODI batting statistics (if available)
- `odb.csv`: Raw ODI batting statistics (if available)
- `twb.csv`: T20 batting statistics (if available)
- `tb.csv`: Test batting statistics (if available)

## Data Format

The CSV files should contain the following columns:

### Required Columns for Training:
- `Player`: Player name
- `Span`: Career span
- `Mat`: Matches played
- `Inns`: Innings batted
- `NO`: Not out innings
- `HS`: Highest score
- `Ave`: Batting average
- `BF`: Balls faced
- `SR`: Strike rate
- `100`: Centuries
- `50`: Half-centuries
- `0`: Ducks (out for zero)
- `4s`: Fours hit
- `6s`: Sixes hit
- `Runs`: Total runs scored (target variable)

### Notes:
- The system automatically handles cleaning of special characters (`*` in HS, `+` in 4s/6s)
- Missing values are handled during preprocessing
- Additional features like 'Consistency' are engineered automatically

## Adding Your Data

1. Place your cricket CSV files in this directory
2. Update the file paths in `src/config.py` if needed
3. Run the training script: `python main.py`

## Sample Data Format

See `sample_player.json` for the expected format when making predictions for individual players.